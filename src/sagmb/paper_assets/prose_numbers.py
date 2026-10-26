"""Number and wording macros of the SAGMB manuscript: ``paper/sagmb/numbers.tex`` with provenance and guards.

    cd repo && PYTHONPATH=src python -m sagmb.make_paper_assets numbers          # write numbers.tex + audit, check
    cd repo && PYTHONPATH=src python -m sagmb.make_paper_assets numbers --check  # check only (exit 1 on a problem)

Adapted from subproject 24 ``src/r2/paper_assets/prose_numbers.py``.  The build

1. evaluates every macro specification of ``prose_numbers_spec.specs()``;
2. writes ``paper/sagmb/numbers.tex``: one ``\\newcommand`` per macro, each preceded by a provenance comment
   (CSV, row filter, column, aggregation; or the ``PRESPECIFIED`` path; or the expression; or the wording
   cases), with the flags ``[helper]`` and ``[allow: ...]`` that the checker reads;
3. writes ``outputs/sagmb/reports/binding_number_audit.csv`` (macro, value, source, use sites in
   ``paper/sagmb/*.tex``);
4. evaluates every wording guard (``require``): the build fails when a regenerated value no longer licenses
   the wording of its sentence;
5. runs the number-binding rules of ``checker.py`` (literal numbers in the prose, undefined and unused macros,
   forbidden words in wording macros).

Specification rules (``prose_numbers_spec.py`` and its parts ``numbers_<part>.py``)
-----------------------------------------------------------------------------------
* Names: ``\\n`` + capital + letters (a number) or ``\\w`` + capital + letters (a wording choice); letters only,
  because LaTeX command names cannot hold digits.  The prose writes ``\\nName{}``.
* ``csv`` + ``query`` (``DataFrame.query``, python engine; ``{nName}`` inserts an earlier raw value) + ``col``:
  without ``agg`` the selected rows must hold one distinct value (otherwise: ambiguous filter); ``agg`` is one
  of ``min max mean median sum count nunique absmax absmin same`` (``same``: all rows print the same).
* ``const``: ``PRESPECIFIED:<section>.<key>[.<key>][[i]]`` (``sagmb.common.PRESPECIFIED``),
  ``json:<path from repo>:<dotted.key>`` (a frozen configuration file) or ``code:<path from repo>:<NAME>``
  (a module-level literal, read with ``ast``); ``agg="len"`` gives the length of a list or dict constant.
* ``expr``: arithmetic over earlier raw values (``{nName}``; ``min max abs round log exp sqrt`` available).
* ``regex``: group 1 of the regex applied to a string value, as a float (``"log(1.10)"`` -> 1.10).
* ``scale`` multiplies the raw value (unit conversion); ``fmt`` fixes the printed form (:func:`fmt_tex`).
* ``cases`` (+ ``otherwise``): a wording macro ``\\wName``.  ``cases`` is a list of ``(condition, text)``; at most
  one condition may hold (overlapping conditions are a build error); with none, ``otherwise`` is used (no
  ``otherwise``: build error).  Conditions see earlier macros.  :func:`bradley` and :func:`tost` build the
  prespecified wording rules (Bradley calibration labels; TOST equivalence outcomes, equivalence on the
  (1 - 2 alpha) interval and association on the (1 - alpha) interval).
* ``require`` (+ ``require_note``): a condition over the raw values of any macros (also later ones) that must hold
  for the sentence that uses the macro; evaluated after all macros; false or failing is a build error.
* ``allow_words``: forbidden words (``checker.FORBIDDEN`` keys) this wording macro may contain; only the TOST
  outcome may say "orthogonal".
* ``helper``: exempt from the unused-macro rule: used only by other macros, or reserved for a sentence not yet
  written (say so in the module of the part).
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .. import common
from . import checker as K
from . import style as S

REF = re.compile(r"\{([nw][A-Z][A-Za-z]*)\}")
NAME_RE = re.compile(r"[nw][A-Z][A-Za-z]*")


def numbers_tex() -> Path:
    return Path(S.PAPER) / "numbers.tex"


def audit_csv() -> Path:
    return Path(S.REPORTS) / "binding_number_audit.csv"


# ----------------------------------------------------------------------------- specification
@dataclass
class Num:
    name: str                       # macro name without backslash
    csv: str | None = None
    query: str | None = None
    col: str | None = None
    fmt: str = "r2"
    agg: str | None = None
    const: str | None = None
    expr: str | None = None
    cases: list | None = None       # wording macro: [(condition, text), ...]
    otherwise: str | None = None
    scale: float | None = None
    regex: str | None = None
    note: str = ""
    helper: bool = False
    require: str | None = None
    require_note: str = ""
    allow_words: tuple = ()
    # filled by evaluate()
    raw: object = None
    tex: str = ""
    status: str = ""                # post hoc flag of the selected CSV rows
    chosen: str = ""                # wording macro: the condition that held ('otherwise' if none)
    error: str = ""

    @property
    def kind(self) -> str:
        return "csv" if self.csv else "constant" if self.const else "expression" if self.expr else \
            "wording" if self.cases is not None else "?"

    @property
    def source(self) -> str:
        if self.csv:
            agg = f" | {self.agg}" if self.agg else ""
            rx = f" | regex {self.regex}" if self.regex else ""
            sc = f" | x {self.scale:g}" if self.scale is not None else ""
            return f"{self.csv} | {self.query or 'all rows'} | {self.col}{agg}{rx}{sc}"
        if self.const:
            agg = f" | {self.agg}" if self.agg else ""
            rx = f" | regex {self.regex}" if self.regex else ""
            sc = f" | x {self.scale:g}" if self.scale is not None else ""
            return f"{self.const}{agg}{rx}{sc}"
        if self.expr:
            sc = f" x {self.scale:g}" if self.scale is not None else ""
            return f"= {self.expr}{sc}"
        if self.cases is not None:
            return f"wording: {self.chosen or '?'}"
        return "?"


# ----------------------------------------------------------------------------- formatting
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
         "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]
ORD = ["zeroth", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
       "eleventh", "twelfth"]
FOLD = {2: "twofold", 3: "threefold", 4: "fourfold", 5: "fivefold", 10: "tenfold"}
FRAC = {0.0: "none", 0.25: "a quarter", 0.5: "half", 0.75: "three quarters", 1.0: "all"}


def _minus(s: str) -> str:
    """Wrap a negative number in ``\\ensuremath``; a value that prints as zero ("-0.00") loses its sign."""
    if s.startswith("-") and not re.search(r"[1-9]", s):
        return s[1:]
    return rf"\ensuremath{{{s}}}" if s.startswith("-") else s


def _round_dir(x: float, nd: int, how: str) -> float:
    f = 10.0 ** nd
    return (math.floor(x * f + 1e-9) if how == "floor" else math.ceil(x * f - 1e-9)) / f


def fmt_tex(x, kind: str) -> str:
    """LaTeX text of value ``x`` in format ``kind``.

    ``rN`` N decimals; ``floorN``/``ceilN`` rounded towards the safe side (for "at least"/"at most"); ``int``
    with ``{,}`` thousands separators; ``plain`` integer without separators (seeds, years); ``pctN`` a fraction
    as a percentage without the % sign; ``sigN`` N significant digits; ``eN`` ``m\\times10^{e}``; ``approxN``
    rounded to N significant digits, trailing zeros dropped (``eN`` below 1e-3 in absolute value); ``pow10`` an
    exact power of ten; ``word``/``Word`` number word (0-20); ``ord`` ordinal word; ``frac`` none/a quarter/half/
    three quarters/all; ``fold`` twofold ...; ``str`` the string with ``_ % &`` escaped; ``text`` a wording macro
    (already LaTeX).  Negative values and powers of ten are wrapped in ``\\ensuremath`` so that a macro works in
    text and in math; a negative value that prints as zero (``-0.001`` in ``r2``) prints without its sign."""
    if kind == "text":
        return str(x)
    if kind == "str":
        return str(x).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
    if x is None or isinstance(x, str) or (isinstance(x, float) and not math.isfinite(x)) or pd.isna(x):
        raise ValueError(f"value {x!r} is not a finite number")
    if isinstance(x, (bool, np.bool_)):
        raise ValueError("boolean value; use a count")
    x = float(x)
    if kind in ("int", "plain"):
        if abs(x - round(x)) > 1e-9:
            raise ValueError(f"{x} is not an integer (round explicitly in the spec)")
        s = f"{int(round(x)):,}".replace(",", "{,}") if kind == "int" else str(int(round(x)))
        return _minus(s)
    if kind in ("word", "Word", "ord"):
        n = int(round(x))
        table = ORD if kind == "ord" else WORDS
        if abs(n - x) > 1e-9 or not 0 <= n < len(table):
            raise ValueError(f"{x} has no {'ordinal' if kind == 'ord' else 'number'} word")
        return table[n].capitalize() if kind == "Word" else table[n]
    if kind == "frac":
        for v, w in FRAC.items():
            if abs(x - v) < 1e-9:
                return w
        raise ValueError(f"{x} has no fraction word")
    if kind == "fold":
        n = int(round(x))
        if abs(n - x) > 1e-9 or n not in FOLD:
            raise ValueError(f"{x} has no -fold word")
        return FOLD[n]
    if kind == "pow10":
        k = math.log10(x) if x > 0 else float("nan")
        if not math.isfinite(k) or abs(k - round(k)) > 1e-9:
            raise ValueError(f"{x} is not a power of ten")
        return rf"\ensuremath{{10^{{{int(round(k))}}}}}"
    m = re.fullmatch(r"(r|floor|ceil|pct|sig|e|approx)(\d+)", kind)
    if m is None:
        raise ValueError(f"unknown format {kind!r}")
    k, nd = m.group(1), int(m.group(2))
    if k == "r":
        return _minus(f"{x:.{nd}f}")
    if k in ("floor", "ceil"):
        return _minus(f"{_round_dir(x, nd, k):.{nd}f}")
    if k == "pct":
        return _minus(f"{100.0 * x:.{nd}f}")
    if k == "sig":
        return _minus(S.fmt_sig(x, nd))
    if k == "approx":
        if x == 0:
            return "0"
        if abs(x) < 1e-3:                                         # no "1.2e-05" in LaTeX
            return fmt_tex(x, f"e{nd}")
        mag = int(math.floor(math.log10(abs(x))))
        v = round(x, nd - 1 - mag)
        if mag >= nd - 1:
            return _minus(f"{int(round(v)):,}".replace(",", "{,}"))
        s = f"{v:.{nd - 1 - mag}f}"                               # fixed point, trailing zeros dropped
        return _minus(s.rstrip("0").rstrip(".") if "." in s else s)
    if x == 0:                                                    # k == "e"
        return "0"
    mant, ex = f"{x:.{nd - 1}e}".split("e")
    return rf"\ensuremath{{{mant}\times10^{{{int(ex)}}}}}"


def plain(tex: str) -> str:
    """Plain-text reading of a macro value (for the audit)."""
    t = tex.replace(r"\ensuremath{", "").replace("{,}", ",").replace(r"\times10^{", "e")
    return t.replace("}", "").replace("{", "").replace(r"\_", "_")


# ----------------------------------------------------------------------------- evaluation
_SAFE = {"__builtins__": {}, "min": min, "max": max, "abs": abs, "round": round, "log": math.log, "exp": math.exp,
         "sqrt": math.sqrt}


def _val(v):
    return v if isinstance(v, str) else float(v)


def _eval(expr: str, raw: dict, what: str):
    names = REF.findall(expr)
    missing = [x for x in names if x not in raw]
    if missing:
        raise KeyError(f"{what} refers to undefined, failed or later macros {missing}")
    env = {x: _val(raw[x]) for x in names}
    return eval(REF.sub(r"\1", expr), _SAFE, env), env  # noqa: S307 - arithmetic and comparisons only


def lookup(obj, path: str):
    """``obj`` indexed by a dotted path with optional list indices (``shared.margins.cond_m_fisher_z``,
    ``shared.state_sensitivities[0]``)."""
    for part in path.split("."):
        m = re.fullmatch(r"([A-Za-z0-9_]+)((?:\[\d+\])*)", part)
        if not m:
            raise ValueError(f"bad path element {part!r}")
        obj = obj[m.group(1)]
        for idx in re.findall(r"\[(\d+)\]", m.group(2)):
            obj = obj[int(idx)]
    return obj


def _const(spec: str):
    kind, _, rest = spec.partition(":")
    if kind == "PRESPECIFIED":
        return lookup(common.PRESPECIFIED, rest)
    if kind == "json":
        path, _, key = rest.partition(":")
        return lookup(json.loads((common.REPO / path).read_text()), key)
    if kind == "code":
        path, _, name = rest.partition(":")
        tree = ast.parse((common.REPO / path).read_text())
        for node in tree.body:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(
                node, ast.AnnAssign) else []
            if any(isinstance(t, ast.Name) and t.id == name for t in targets) and node.value is not None:
                return ast.literal_eval(node.value)
        raise KeyError(f"{name} is not a module-level literal in {path}")
    raise ValueError(f"unknown constant source {spec!r}")


def _post_hoc_status(sel: pd.DataFrame, col: str) -> str:
    out = []
    if "analysis_status" in sel.columns:
        st = set(sel["analysis_status"].dropna().astype(str))
        if "post_hoc" in st:
            out.append("post_hoc" if len(st) == 1 else "partly_post_hoc")
    if "post_hoc_columns" in sel.columns:
        ph = set()
        for v in sel["post_hoc_columns"].dropna().astype(str):
            ph |= {c.strip() for c in v.split(";")}
        if col in ph or any(p.endswith("*") and col.startswith(p[:-1]) for p in ph):
            out.append("post_hoc_column")
    return ";".join(out)


def _csv_value(n: Num, df: pd.DataFrame, raw: dict):
    q = n.query
    if q:
        refs = REF.findall(q)
        missing = [x for x in refs if x not in raw]
        if missing:
            raise KeyError(f"query refers to undefined, failed or later macros {missing}")
        q = REF.sub(lambda mm: repr(_val(raw[mm.group(1)])), q)
    sel = df.query(q, engine="python") if q else df
    if sel.empty:
        raise ValueError("filter selects no rows")
    if n.col not in sel.columns:
        raise KeyError(f"column {n.col!r} not in {n.csv}")
    vals = sel[n.col]
    n.status = _post_hoc_status(sel, n.col)
    if n.agg is None:
        u = vals.drop_duplicates()
        if len(u) > 1:
            raise ValueError(f"{len(sel)} rows with {len(u)} distinct values (ambiguous filter)")
        return vals.iloc[0]
    if n.agg == "count":
        return len(sel)
    if n.agg == "nunique":
        return vals.nunique()
    if n.agg in ("min", "max", "mean", "median", "sum"):
        return getattr(vals.astype(float), n.agg)()
    if n.agg in ("absmax", "absmin"):
        return getattr(vals.astype(float).abs(), n.agg[3:])()
    if n.agg == "same":
        sc = n.scale if n.scale is not None else 1.0
        printed = {fmt_tex(x * sc, n.fmt) for x in vals.astype(float)}
        if len(printed) > 1:
            raise ValueError(f"agg 'same': the selected rows print differently {sorted(printed)}")
        return vals.astype(float).iloc[0]
    raise ValueError(f"unknown agg {n.agg!r}")


def _wording(n: Num, raw: dict) -> str:
    held = []
    for cond, text in n.cases:
        ok, _ = _eval(cond, raw, "case condition")
        if bool(ok):
            held.append((cond, text))
    if len(held) > 1:
        raise ValueError(f"overlapping cases: {[c for c, _ in held]}")
    if held:
        n.chosen = held[0][0]
        return held[0][1]
    if n.otherwise is None:
        raise ValueError("no case holds and there is no 'otherwise'")
    n.chosen = "otherwise"
    return n.otherwise


def evaluate(specs: list[Num]) -> list[Num]:
    """Evaluate the specifications in order (an error is recorded on the macro, never raised)."""
    cache: dict[str, pd.DataFrame] = {}
    raw: dict[str, object] = {}
    for n in specs:
        try:
            if sum(x is not None for x in (n.csv, n.const, n.expr, n.cases)) != 1:
                raise ValueError("exactly one source (csv, const, expr or cases) is required")
            if n.csv:
                if n.csv not in cache:
                    cache[n.csv] = pd.read_csv(Path(S.TABLES) / n.csv, low_memory=False)
                v = _csv_value(n, cache[n.csv], raw)
            elif n.const:
                v = _const(n.const)
                if n.agg == "len":
                    v = len(v)
                elif n.agg is not None:
                    raise ValueError(f"constants take only agg='len', not {n.agg!r}")
            elif n.expr:
                v, _ = _eval(n.expr, raw, "expr")
            else:
                v = _wording(n, raw)
            if n.regex:
                mm = re.search(n.regex, str(v))
                if not mm:
                    raise ValueError(f"regex {n.regex!r} does not match {v!r}")
                v = float(mm.group(1))
            if n.scale is not None:
                v = float(v) * n.scale
            if isinstance(v, (np.integer, np.floating)):
                v = v.item()
            n.tex = fmt_tex(v, "text" if n.cases is not None else n.fmt)
            n.raw = v
            raw[n.name] = v
        except Exception as e:  # noqa: BLE001 - every failure is reported
            n.error = f"{type(e).__name__}: {e}"
            n.tex = r"\textbf{??}"
    return specs


def check_requires(specs: list[Num]) -> list[str]:
    """Evaluate every wording guard (``Num.require``) over the raw values of all macros."""
    raw = {n.name: n.raw for n in specs if not n.error}
    errs = []
    for n in specs:
        if not n.require:
            continue
        what = f"{n.name}: guard [{n.require_note or 'unnamed'}] {n.require}"
        try:
            ok, env = _eval(n.require, raw, "guard")
        except Exception as e:  # noqa: BLE001
            errs.append(f"{what}: {type(e).__name__}: {e}")
            continue
        if not bool(ok):
            vals = ", ".join(f"{x}={v!r}" if isinstance(v, str) else f"{x}={v:.6g}" for x, v in env.items())
            errs.append(f"{what} is FALSE ({vals}): reword the sentence or fix the data")
    return errs


def validate_names(specs: list[Num]) -> list[str]:
    errs, seen = [], set()
    for n in specs:
        if not NAME_RE.fullmatch(n.name):
            errs.append(f"{n.name}: macro names are 'n' or 'w' + capital letter + letters only")
        elif n.name.startswith("w") != (n.cases is not None):
            errs.append(f"{n.name}: wording macros (cases) start with 'w', number macros with 'n'")
        if n.name in seen:
            errs.append(f"{n.name}: defined twice")
        seen.add(n.name)
        if n.name in K.LATEX_CLASH or n.name.startswith(("nLeft", "nRight")):
            errs.append(f"{n.name}: clashes with an amssymb command")
        unknown = [w for w in n.allow_words if w not in {f.key for f in K.FORBIDDEN}]
        if unknown:
            errs.append(f"{n.name}: allow_words {unknown} are not checker.FORBIDDEN keys")
    return errs


def wording_problems(specs: list[Num]) -> list[str]:
    """LaTeX safety and forbidden words of every possible text of every wording macro."""
    errs = []
    for n in specs:
        if n.cases is None:
            continue
        texts = [t for _, t in n.cases] + ([n.otherwise] if n.otherwise is not None else [])
        for t in texts:
            for p in S.latex_text_problems(t):
                errs.append(f"{n.name}: text {t!r}: {p}")
            for p in K.scan_words("numbers.tex", t, allow_words=n.allow_words):
                errs.append(f"{n.name}: text {t!r}: {p.message}")
    return errs


# ----------------------------------------------------------------------------- prespecified wording rules
def bradley_bounds() -> tuple[float, float]:
    """The calibration band of ``PRESPECIFIED['shared']['bradley_rule']``, checked against the rule's other
    clauses and against Bradley's (1978) liberal criterion [alpha/2, 3 alpha/2] at ``alpha``."""
    rule = common.PRESPECIFIED["shared"]["bradley_rule"]
    alpha = float(common.PRESPECIFIED["shared"]["alpha"])
    m = re.search(r"lies in \[\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]", rule)
    if not m:
        raise ValueError(f"bradley_rule has no calibration band: {rule!r}")
    lo, hi = float(m.group(1)), float(m.group(2))
    if not (re.search(rf"lower limit > {re.escape(m.group(2))}\b", rule)
            and re.search(rf"upper limit < {re.escape(m.group(1))}\b", rule) and "unclear otherwise" in rule):
        raise ValueError(f"bradley_rule clauses do not match its band [{lo}, {hi}]: {rule!r}")
    if abs(lo - alpha / 2) > 1e-12 or abs(hi - 1.5 * alpha) > 1e-12:
        raise ValueError(f"bradley_rule band [{lo}, {hi}] is not [alpha/2, 3 alpha/2] at alpha = {alpha}")
    return lo, hi


BRADLEY_TEXT = {"calibrated": "calibrated", "anti": "anti-conservative", "conservative": "conservative",
                "unclear": "of unclear calibration"}


def bradley(name: str, lo: str, hi: str, texts: dict | None = None, note: str = "") -> Num:
    """Wording macro ``name`` = the Bradley label of a rejection rate whose Monte Carlo 95% interval is
    ``[{lo}, {hi}]`` (macro names): calibrated if the interval lies in the band, anti-conservative if its lower
    limit is above it, conservative if its upper limit is below it, unclear otherwise."""
    b_lo, b_hi = bradley_bounds()
    t = {**BRADLEY_TEXT, **(texts or {})}
    L, H = "{" + lo + "}", "{" + hi + "}"
    return Num(name, cases=[(f"{b_lo!r} <= {L} and {H} <= {b_hi!r}", t["calibrated"]),
                            (f"{L} > {b_hi!r}", t["anti"]),
                            (f"{H} < {b_lo!r}", t["conservative"])],
               otherwise=t["unclear"], require=f"{L} <= {H}", require_note="interval limits in order",
               note=note or f"Bradley rule (PRESPECIFIED shared.bradley_rule) on [{lo}, {hi}]")


TOST_TEXT = {"equivalent": "equivalent within the margin", "associated_within": "associated but within the margin",
             "associated": "associated", "inconclusive": "inconclusive", "not_assessable": "not assessable"}


def tost(name: str, lo: str, hi: str, margin: str, *, assoc_lo: str, assoc_hi: str, assessable: str | None = None,
         texts: dict | None = None, note: str = "") -> Num:
    """Wording macro ``name`` = the prespecified TOST outcome of an estimate (macro names):

    ``[{lo}, {hi}]`` is the (1 - 2 alpha) interval, used for equivalence (TOST at level alpha against the margin
    ``{margin}``); ``[{assoc_lo}, {assoc_hi}]`` is the (1 - alpha) interval, used for association (two-sided test
    of zero at level alpha), so that neither decision is made at level 2 alpha (C4 plan: 90% percentile interval
    for TOST, 95% for association).

    * equivalent: the (1 - 2 alpha) interval lies inside (-margin, margin) and the (1 - alpha) interval includes 0;
    * associated but within the margin: inside (-margin, margin) and the (1 - alpha) interval excludes 0;
    * associated: the (1 - alpha) interval excludes 0 and the (1 - 2 alpha) interval is not inside the margin;
    * inconclusive: the (1 - alpha) interval includes 0 and the (1 - 2 alpha) interval is not inside the margin;
    * not assessable: the macro ``assessable`` (0/1, e.g. the outcome-blind gate) is 0.

    Exactly one outcome holds.  The guard requires both intervals in order, the (1 - alpha) interval to contain
    the (1 - 2 alpha) one, and a positive margin.  This is the only macro allowed to say "orthogonal" (``texts``)."""
    t = {**TOST_TEXT, **(texts or {})}
    L, H, M = "{" + lo + "}", "{" + hi + "}", "{" + margin + "}"
    AL, AH = "{" + assoc_lo + "}", "{" + assoc_hi + "}"
    inside = f"(-{M} < {L} and {H} < {M})"
    excl = f"({AL} > 0 or {AH} < 0)"
    gate = f" and {{{assessable}}} == 1" if assessable else ""
    cases = [(f"{inside} and not {excl}{gate}", t["equivalent"]),
             (f"{inside} and {excl}{gate}", t["associated_within"]),
             (f"not {inside} and {excl}{gate}", t["associated"]),
             (f"not {inside} and not {excl}{gate}", t["inconclusive"])]
    if assessable:
        cases.append((f"{{{assessable}}} == 0", t["not_assessable"]))
    return Num(name, cases=cases, require=f"{L} <= {H} and {AL} <= {L} and {H} <= {AH} and {M} > 0",
               require_note="intervals in order and nested ((1 - alpha) contains (1 - 2 alpha)), margin > 0",
               allow_words=("orthogonal",),
               note=note or f"TOST outcome: equivalence on [{lo}, {hi}] against +-{margin}, association on "
                            f"[{assoc_lo}, {assoc_hi}]")


# ----------------------------------------------------------------------------- render, audit
HEADER = [
    "% paper/sagmb/numbers.tex -- GENERATED by src/sagmb/paper_assets/prose_numbers.py",
    "% (python -m sagmb.make_paper_assets numbers); do not edit.  One macro per number or wording choice of the",
    "% manuscript.  Provenance per macro: <csv> | <row filter> | <column> [| aggregation] [| x scale], a",
    "% PRESPECIFIED / json / code constant, '= expression' over earlier macros, or the wording case that held.",
    "% Flags: [status] post hoc rows, [helper] used only by other macros, [allow: ...] words a wording macro may use.",
    "",
]


def render(specs: list[Num]) -> str:
    out = list(HEADER)
    for n in specs:
        if n.cases is not None:
            for cond, text in n.cases:
                out.append(f"%   case: {cond} -> {text}".replace("\n", " "))
            if n.otherwise is not None:
                out.append(f"%   otherwise -> {n.otherwise}".replace("\n", " "))
        st = f" [{n.status}]" if n.status else ""
        note = f" -- {n.note}" if n.note else ""
        req = f" -- requires ({n.require_note}): {n.require}" if n.require else ""
        flags = (" [helper]" if n.helper else "") + (f" [allow: {', '.join(n.allow_words)}]" if n.allow_words else "")
        out.append(f"% {n.source}{st}{note}{req}{flags}".replace("\n", " "))
        out.append(rf"\newcommand{{\{n.name}}}{{{n.tex}}}")
    return "\n".join(out) + "\n"


def audit_frame(specs: list[Num], uses: dict[str, list[str]]) -> pd.DataFrame:
    rows = []
    for n in specs:
        rows.append(dict(
            macro="\\" + n.name, value=plain(n.tex), value_tex=n.tex, kind=n.kind, source=n.source,
            raw=(f"{float(n.raw):.10g}" if isinstance(n.raw, (int, float)) and not isinstance(n.raw, bool)
                 else str(n.raw)),
            fmt="text" if n.cases is not None else n.fmt, csv=n.csv or "", filter=n.query or "",
            column=n.col or "", agg=n.agg or "", constant=n.const or "", expression=n.expr or "",
            scale="" if n.scale is None else f"{n.scale:g}", analysis_status=n.status, require=n.require or "",
            require_note=n.require_note, note=n.note, helper=n.helper, used_in=";".join(uses.get(n.name, []))))
    return pd.DataFrame(rows)


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- build
BINDING_KINDS = ("literal-number", "literal-ref", "macro-undefined", "macro-unused", "forbidden-word")


def load_specs() -> list[Num]:
    from . import prose_numbers_spec as SPEC
    return SPEC.specs()


def build(write: bool = True, check_only: bool = False, verbose: bool = True,
          specs: list[Num] | None = None) -> int:
    """Evaluate, (write), and check; returns 0 if there is no problem, 1 otherwise."""
    specs = evaluate(specs if specs is not None else load_specs())
    errs = (validate_names(specs) + [f"{n.name}: {n.error}" for n in specs if n.error] + check_requires(specs)
            + wording_problems(specs))
    tex = render(specs)
    if write and not check_only and not errs:
        _write_atomic(numbers_tex(), tex)
    if check_only and not errs and (not numbers_tex().exists() or numbers_tex().read_text() != tex):
        errs.append("paper/sagmb/numbers.tex is missing or not current "
                    "(run: python -m sagmb.make_paper_assets numbers)")
    probs = [p for p in K.check_paper(Path(S.PAPER), numbers_text=tex) if p.kind in BINDING_KINDS]
    if write and not check_only and not errs:
        a = audit_frame(specs, K.macro_use_sites(Path(S.PAPER)))
        audit_csv().parent.mkdir(parents=True, exist_ok=True)
        buf = a.to_csv(index=False, lineterminator="\n")
        _write_atomic(audit_csv(), buf)
    if errs:
        print(f"[numbers] {len(errs)} specification errors:")
        for e in errs:
            print("   ", e)
    if probs or verbose:
        K.report(probs, "[numbers]")
    if verbose:
        print(f"[numbers] {len(specs)} macros ({sum(n.helper for n in specs)} helpers, "
              f"{sum(n.cases is not None for n in specs)} wording, {sum(bool(n.require) for n in specs)} guards)"
              + ("" if check_only or errs or not write else f"; wrote {numbers_tex()} and {audit_csv()}"))
    return 1 if errs or probs else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sagmb.paper_assets.prose_numbers", description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="only check (numbers.tex current, prose bound)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    return build(write=True, check_only=a.check, verbose=not a.quiet)


if __name__ == "__main__":
    sys.exit(main())
