"""CSV -> booktabs LaTeX tables for the SAGMB manuscript (tables are text, never images).

Adapted from subproject 24 ``src/r2/paper_assets/textable.py``.  Every printed number goes through
:class:`Table`, which

* reads the source CSVs of ``data/sagmb/tables/`` (each table starts with a provenance comment naming its CSVs,
  their SHA-256 prefixes and the row filters);
* formats each value with ONE of the fixed formats of :data:`KINDS`, so that ratios, p-values, counts,
  proportions ... print the same way in every table;
* registers every printed cell (CSV, row, column, raw value, format, text) in ``Table.cells``, so the tests can
  re-read the CSVs and check that every printed number round-trips;
* writes a ``table`` float: caption (short title, SAGMB) and label above a ``tabular`` with ``\\toprule``,
  ``\\midrule``, ``\\bottomrule`` and no vertical rules, then the table footnotes (lettered markers,
  :meth:`Table.footnote`), general notes and the post hoc note in a ``\\footnotesize`` block.  ``\\footnote``
  is never used (SAGMB: avoid footnotes).

The quick path for a plain table is :func:`csv_table` with one :class:`Col` per column::

    t = csv_table("tab_data", "data_summary.csv",
                  [Col("dataset", "Dataset"), Col("n_donors", "Donors", "count", "r"),
                   Col("n_cells", "Cells", "count", "r", footnote="After QC and deduplication.")],
                  caption="Data.", query="role != 'tests_and_legacy_only'")
    t.write()                                   # paper/sagmb/tables/tab_data.tex

:func:`compile_problems` compiles tables standalone with ``pdflatex`` (if installed) and reports LaTeX errors,
overfull boxes wider than 1 pt and floats too large for the page.
"""
from __future__ import annotations

import math
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from . import style as S

DAG = r"$^{\dagger}$"
DASH = "--"
POSTHOC_NOTE = (r"$^{\dagger}$\,Post hoc: defined after results of the stage had been seen "
                r"(decision log, status post\_hoc).")
FOOTNOTE_MARKS = "abcdefghijklmnopqrstuvwxyz"

# Preamble of the standalone compile check; kept in line with paper/sagmb/main.tex.
PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage{mathptmx}
\usepackage[margin=2.5cm]{geometry}
\usepackage{booktabs,multirow,array,amsmath,amssymb,caption}
\captionsetup{font=small,labelfont=bf}
\begin{document}
"""


# ----------------------------------------------------------------------------- escaping
_TEX_REPL = [
    ("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
    ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}"),
]
_UNICODE = {"≥": r"$\geq$", "≤": r"$\leq$", "×": r"$\times$", "−": "--", "–": "--", "—": "---",
            "→": r"$\to$", "≈": r"$\approx$", "±": r"$\pm$", "α": r"$\alpha$", "β": r"$\beta$",
            "δ": r"$\delta$", "Δ": r"$\Delta$", "θ": r"$\theta$", "κ": r"$\kappa$", "λ": r"$\lambda$",
            "μ": r"$\mu$", "ρ": r"$\rho$", "σ": r"$\sigma$", "τ": r"$\tau$", "π": r"$\pi$",
            "’": "'", "‘": "`", "“": "``", "”": "''", "·": r"$\cdot$",
            "é": r"\'e", "ü": r'\"u', "ö": r'\"o', "ä": r'\"a', "ó": r"\'o", "á": r"\'a"}


def tex(s) -> str:
    """Escape plain text for LaTeX (special characters and the unicode used in labels)."""
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return DASH
    s = str(s)
    for a, b in _TEX_REPL:
        s = s.replace(a, b)
    for a, b in _UNICODE.items():
        s = s.replace(a, b)
    return s


def breakable(s) -> str:
    """``tex`` plus line-break opportunities after '.', '_' and '/' inside long identifiers."""
    out = tex(s).replace(r"\_", r"\_\allowbreak{}")
    out = re.sub(r"\.(?=[A-Za-z])", r".\\allowbreak{}", out)
    return out.replace("/", "/\\allowbreak{}")


# ----------------------------------------------------------------------------- formats
def _isnum(x) -> bool:
    if x is None or isinstance(x, (bool, np.bool_, str)):
        return False
    try:
        return not pd.isna(x)
    except (TypeError, ValueError):
        return False


def _fixed(x, d):
    if not _isnum(x):
        return DASH
    x = float(x)
    if math.isinf(x):
        return r"$\infty$" if x > 0 else r"$-\infty$"
    s = f"{x:.{d}f}"
    if s.startswith("-") and float(s) == 0.0:
        s = s[1:]
    return s.replace("-", "$-$", 1) if s.startswith("-") else s


def _sci(x, sig=2):
    """$m\\times 10^{e}$ with ``sig`` significant digits."""
    if not _isnum(x):
        return DASH
    x = float(x)
    if x == 0:
        return "0"
    if math.isinf(x):
        return r"$\infty$"
    mant, exp = f"{x:.{sig - 1}e}".split("e")
    return f"${mant}\\times 10^{{{int(exp)}}}$"


def _count(x):
    if not _isnum(x):
        return DASH
    x = float(x)
    if math.isinf(x):
        return r"$\infty$"
    return f"{int(round(x)):,}".replace(",", "{,}")


def _sig(x, sig=2):
    if not _isnum(x):
        return DASH
    x = float(x)
    if x == 0:
        return "0"
    if math.isinf(x):
        return r"$\infty$"
    if abs(x) < 1e-3:
        return _sci(x, sig)
    mag = int(math.floor(math.log10(abs(x))))
    d = max(sig - 1 - mag, 0)
    out = f"{x:.{d}f}"
    if d > 0 and abs(float(out)) >= 10.0 ** (mag + 1):      # 0.00996 -> 0.0100: drop one decimal
        out = f"{x:.{d - 1}f}"
    return out.replace("-", "$-$", 1) if out.startswith("-") else out


def _p(x):
    """p-value: >= 0.995 printed as 1, >= 0.1 with 2 decimals, smaller in scientific notation (2 digits)."""
    if not _isnum(x):
        return DASH
    x = float(x)
    if x >= 0.995:
        return "1"
    if x >= 0.1:
        return _fixed(x, 2)
    return _sci(x, 2)


def _prop(x):
    """Rejection rate / coverage / proportion: 3 decimals (Monte Carlo resolution of rates near 0.05)."""
    return _fixed(x, 3)


def _pct(x, d=1):
    if not _isnum(x):
        return DASH
    return _fixed(100.0 * float(x), d)


KINDS: dict[str, Callable] = {
    "ratio": lambda x: _fixed(x, 2),      # ratios, correlations, effect sizes
    "ratio3": lambda x: _fixed(x, 3),
    "prop": _prop,                        # rejection rates, coverages, proportions
    "num0": lambda x: _fixed(x, 0),
    "num1": lambda x: _fixed(x, 1),
    "num2": lambda x: _fixed(x, 2),
    "num4": lambda x: _fixed(x, 4),
    "count": _count,                      # integers with {,} thousands separators
    "p": _p,
    "sig2": lambda x: _sig(x, 2),
    "sig3": lambda x: _sig(x, 3),
    "sci2": lambda x: _sci(x, 2),
    "pct": lambda x: _pct(x, 1),          # a fraction printed as a percentage (no % sign)
    "pct0": lambda x: _pct(x, 0),
}
TEXT_KINDS = ("text", "tex")              # escaped string / raw LaTeX (not numbers; not round-tripped)


def fmt(x, kind: str) -> str:
    if kind == "text":
        return tex(x)
    if kind == "tex":
        return DASH if x is None or (isinstance(x, float) and math.isnan(x)) else str(x)
    return KINDS[kind](x)


def parse_number(text: str) -> float:
    """Parse a printed number back to float (inverse of the numeric formats, for the tests)."""
    t = text.strip()
    if t in (DASH, ""):
        return float("nan")
    t = t.replace(r"$\leq$", "").replace(r"$\geq$", "").replace("{,}", "")
    t = t.replace(r"$-\infty$", "-inf").replace(r"$\infty$", "inf").replace("$-$", "-")
    m = re.fullmatch(r"\$?(-?[0-9.]+)\\times 10\^\{(-?\d+)\}\$?", t)
    if m:
        return float(m.group(1)) * 10.0 ** int(m.group(2))
    return float(t.strip("$"))


# ----------------------------------------------------------------------------- cells
@dataclass
class Cell:
    table: str
    csv: str | None
    row: int | None          # 0-based data-row number in the CSV
    column: str | None
    value: float | str | None
    kind: str
    text: str
    derived: bool = False
    sources: list = field(default_factory=list)   # [(csv, row, column, value)] of a derived cell


@dataclass(frozen=True)
class Col:
    """One column of :func:`csv_table`."""
    key: str                         # CSV column
    header: str                      # LaTeX header text
    kind: str = "text"               # a KINDS format, 'text' (escaped) or 'tex' (raw LaTeX)
    align: str = "l"                 # l, c, r or p{..}
    footnote: str | None = None      # lettered table footnote attached to the header


class Table:
    """Builder for one LaTeX table (one ``table`` float, possibly several panels)."""

    def __init__(self, name: str, caption: str, label: str | None = None, short_caption: str | None = None):
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
            raise ValueError(f"table name {name!r}: letters, digits and underscores")
        probs = S.latex_text_problems(caption)
        if probs:
            raise ValueError(f"{name}: caption is not LaTeX-safe: {'; '.join(probs)}")
        self.name = name
        self.label = label or f"tab:{name}"
        if not self.label.startswith("tab:"):
            raise ValueError(f"{name}: table labels start with 'tab:'")
        self.caption = caption
        self.short_caption = short_caption
        self.prov = S.Provenance(f"paper/sagmb/tables/{name}.tex")
        self.cells: list[Cell] = []
        self.footnotes: list[str] = []
        self.notes: list[str] = []
        self.uses_posthoc = False
        self.tex = ""
        self._dfs: dict[str, pd.DataFrame] = {}

    # ------------------------------------------------------------------ reading
    def read(self, csv: str, filt: str | None = None) -> pd.DataFrame:
        """The CSV as a frame with bookkeeping columns ``_csv`` and ``_row`` (``filt`` is only recorded)."""
        csv = csv if csv.endswith(".csv") else csv + ".csv"
        if csv not in self._dfs:
            df = pd.read_csv(Path(S.TABLES) / csv, low_memory=False)
            df["_csv"] = csv
            df["_row"] = np.arange(len(df))
            self._dfs[csv] = df
        self.prov.note(csv, filt)
        return self._dfs[csv]

    # ------------------------------------------------------------------ cells
    def v(self, r: pd.Series | None, col: str, kind: str = "ratio", prefix: str = "") -> str:
        """Format column ``col`` of CSV row ``r`` (a row of a frame returned by :meth:`read`)."""
        if r is None or col not in r.index:
            return DASH
        val = r[col]
        text = fmt(val, kind)
        if text != DASH:
            self.cells.append(Cell(self.name, r["_csv"], int(r["_row"]), col,
                                   val if kind in TEXT_KINDS else _to_float(val), kind, text))
        return prefix + text if text != DASH else text

    def d(self, value, kind: str, sources: Sequence[tuple[pd.Series, str]] = ()) -> str:
        """Format a value derived by the table code from CSV cells (``sources``: rows and columns)."""
        text = fmt(value, kind)
        if text != DASH:
            src = [(r["_csv"], int(r["_row"]), c, r[c]) for r, c in sources]
            self.cells.append(Cell(self.name, None, None, None, _to_float(value), kind, text,
                                   derived=True, sources=src))
        return text

    def ci(self, r, lo: str, hi: str, kind: str = "ratio") -> str:
        a, b = self.v(r, lo, kind), self.v(r, hi, kind)
        if a == DASH and b == DASH:
            return ""
        a, b = (_signed_zero(r, c, x) for c, x in ((lo, a), (hi, b)))
        return f"[{a}, {b}]"

    def est_ci(self, r, col: str, lo: str, hi: str, kind: str = "ratio", stack: bool = False) -> str:
        e = self.v(r, col, kind)
        c = self.ci(r, lo, hi, kind)
        if e == DASH or not c:
            return e
        return stacked(e, c) if stack else f"{e} {c}"

    def p(self, r, col: str, floor_col: str | None = None) -> str:
        """p-value; printed as $\\leq$ floor when it equals the resampling floor in ``floor_col``."""
        text = self.v(r, col, "p")
        if text == DASH or floor_col is None or floor_col not in r.index:
            return text
        pv, fl = r[col], r[floor_col]
        if _isnum(pv) and _isnum(fl) and float(pv) <= float(fl) * (1 + 1e-9):
            return r"$\leq$" + text
        return text

    def ph(self) -> str:
        """Dagger for a post hoc row or column (adds the post hoc note)."""
        self.uses_posthoc = True
        return DAG

    def ph_if(self, flag: bool) -> str:
        return self.ph() if flag else ""

    def footnote(self, text: str) -> str:
        """Register a table footnote and return its marker (``\\textsuperscript{a}``, b, ...)."""
        if text not in self.footnotes:
            if len(self.footnotes) >= len(FOOTNOTE_MARKS):
                raise ValueError(f"{self.name}: too many table footnotes")
            self.footnotes.append(text)
        return r"\textsuperscript{" + FOOTNOTE_MARKS[self.footnotes.index(text)] + "}"

    def note(self, text: str) -> None:
        """A general note under the table (no marker)."""
        if text not in self.notes:
            self.notes.append(text)

    # ------------------------------------------------------------------ rendering
    def render(self, colspec: str, header: Sequence[str], body: Sequence, *, tabcolsep: float | None = None,
               size: str = "small", placement: str = "tbp", arraystretch: float | None = None,
               continued: str | None = None) -> str:
        """Return (and keep in ``self.tex``) the LaTeX source of the table.

        ``header``: header lines without the trailing ``\\\\`` (``\\cmidrule`` lines as separate items).
        ``body``: rows (lists of cell strings) or markers ``("panel", text)``, ``("midrule",)``,
        ``("addlinespace",)``, ``("raw", latex)``."""
        out = self._float_head(size=size, placement=placement, tabcolsep=tabcolsep, arraystretch=arraystretch,
                               continued=continued)
        out += self._tabular(colspec, header, body)
        out += self._float_tail()
        self.tex = "\n".join(out) + "\n"
        return self.tex

    def write(self, out_dir: Path | None = None) -> Path:
        if not self.tex:
            raise ValueError(f"{self.name}: render() first")
        out = Path(out_dir) if out_dir is not None else S.tab_dir()
        out.mkdir(parents=True, exist_ok=True)
        p = out / f"{self.name}.tex"
        tmp = p.with_suffix(".tex.tmp")
        tmp.write_text(self.tex)
        tmp.replace(p)
        return p

    def _float_head(self, *, size, placement, tabcolsep, arraystretch, continued) -> list[str]:
        out = [self.prov.tex_comment().rstrip("\n"), f"\\begin{{table}}[{placement}]"]
        if continued:       # a continuation keeps the number of the first part (caption package)
            out.append("\\ContinuedFloat")
        out += ["\\centering", f"\\{size}"]
        if tabcolsep is not None:
            out.append(f"\\setlength{{\\tabcolsep}}{{{tabcolsep}pt}}")
        if arraystretch is not None:
            out.append(f"\\renewcommand{{\\arraystretch}}{{{arraystretch}}}")
        cap = self.caption + (f" {continued}" if continued else "")
        sc = f"[{self.short_caption}]" if self.short_caption else ""
        out += [f"\\caption{sc}{{{cap}}}", f"\\label{{{self.label}}}"]
        return out

    def _float_tail(self) -> list[str]:
        notes = [r"\textsuperscript{" + FOOTNOTE_MARKS[i] + r"}\," + t for i, t in enumerate(self.footnotes)]
        notes += list(self.notes)
        if self.uses_posthoc:
            notes.append(POSTHOC_NOTE)
        out = []
        if notes:
            out += ["\\par\\smallskip", "\\begin{minipage}{\\linewidth}\\footnotesize", "\n\n".join(notes),
                    "\\end{minipage}"]
        out.append("\\end{table}")
        return out

    def _tabular(self, colspec: str, header: Sequence[str], body: Sequence) -> list[str]:
        if "|" in colspec:
            raise ValueError(f"{self.name}: no vertical rules (booktabs)")
        ncol = ncols(colspec)
        out = [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule"]
        for h in header:
            out.append(h if h.lstrip().startswith("\\cmidrule") else h + " \\\\")
        out.append("\\midrule")
        first = True
        for item in body:
            if isinstance(item, tuple):
                tag = item[0]
                if tag == "panel":
                    if not first:
                        out.append("\\addlinespace[3pt]")
                    out.append(f"\\multicolumn{{{ncol}}}{{@{{}}l}}{{\\emph{{{item[1]}}}}} \\\\")
                elif tag == "midrule":
                    out.append("\\midrule")
                elif tag == "addlinespace":
                    out.append("\\addlinespace[2pt]")
                elif tag in ("raw", "cmidrule"):
                    out.append(item[1])
                else:
                    raise ValueError(f"{self.name}: unknown body marker {tag!r}")
                first = False
                continue
            cells = list(item)
            span = sum(int(m.group(1)) if (m := re.match(r"\\multicolumn\{(\d+)\}", c)) else 1 for c in cells)
            if span != ncol:
                raise ValueError(f"{self.name}: row spans {span} columns, colspec has {ncol}: {cells}")
            out.append(" & ".join(cells) + " \\\\")
            first = False
        out += ["\\bottomrule", "\\end{tabular}"]
        return out


def csv_table(name: str, csv: str, cols: Sequence[Col], caption: str, *, label: str | None = None,
              query: str | None = None, sort_by: str | list | None = None, notes: Sequence[str] = (),
              short_caption: str | None = None, **render_kw) -> Table:
    """One CSV (optionally filtered with ``DataFrame.query`` and sorted) as one table, one row per CSV row."""
    t = Table(name, caption, label=label, short_caption=short_caption)
    df = t.read(csv, query)
    missing = [c.key for c in cols if c.key not in df.columns]
    if missing:
        raise KeyError(f"{name}: columns {missing} not in {csv}")
    sel = df.query(query, engine="python") if query else df
    if sel.empty:
        raise ValueError(f"{name}: no rows selected from {csv}")
    if sort_by is not None:
        sel = sel.sort_values(sort_by, kind="stable")
    header = [" & ".join(c.header + (t.footnote(c.footnote) if c.footnote else "") for c in cols)]
    body = [[t.v(r, c.key, c.kind) for c in cols] for _, r in sel.iterrows()]
    for n in notes:
        t.note(n)
    t.render("@{}" + "".join(c.align for c in cols) + "@{}", header, body, **render_kw)
    return t


def _signed_zero(r, col: str, text: str) -> str:
    """A negative bound printed as zero keeps its sign (and one more decimal where that shows it), so an
    interval that excludes 0 does not seem to touch it; the registered cell keeps the plain text."""
    if r is None or col not in r.index or not _isnum(r[col]):
        return text
    x = float(r[col])
    m = re.fullmatch(r"0(?:\.(0+))?", text)
    if x < 0 and m:
        d = len(m.group(1) or "") + 1
        finer = f"{abs(x):.{d}f}"
        return "$-$" + (finer if float(finer) != 0.0 else text)
    return text


def _body_lines(item) -> float:
    if isinstance(item, tuple):
        return 1.2 if item[0] == "panel" else 0.3
    return 1.9 if any("\\\\[-1pt]" in c for c in item) else 1.0


def split_body(body: Sequence, max_lines: float) -> list[list]:
    """Split a body into chunks of at most ``max_lines`` printed lines, preferably before a panel title."""
    chunks, cur, n = [], [], 0.0
    for item in body:
        w = _body_lines(item)
        is_panel = isinstance(item, tuple) and item[0] == "panel"
        if cur and (n + w > max_lines or (is_panel and n > 0.75 * max_lines)):
            chunks.append(cur)
            cur, n = [], 0.0
        if not cur and isinstance(item, tuple) and item[0] in ("addlinespace", "midrule"):
            continue
        cur.append(item)
        n += w
    if cur:
        chunks.append(cur)
    return chunks


def render_split(table: Table, colspec: str, header: Sequence[str], body: Sequence, *, max_lines: float = 46,
                 **kw) -> str:
    """Render ``body`` as one or more ``table`` floats; parts after the first are ``\\ContinuedFloat``s
    captioned "(continued)" and labelled ``<label>-b``, ``-c``, ...; notes go under the last part only."""
    parts = split_body(body, max_lines)
    if len(parts) <= 1:
        return table.render(colspec, header, body, **kw)
    out = []
    saved = (table.footnotes, table.notes, table.uses_posthoc, table.label)
    for i, part in enumerate(parts):
        last = i == len(parts) - 1
        table.footnotes = saved[0] if last else []
        table.notes = saved[1] if last else []
        table.uses_posthoc = saved[2] if last else False
        table.label = saved[3] if i == 0 else f"{saved[3]}-{chr(ord('a') + i)}"
        src = table.render(colspec, header, part, continued="(continued)" if i else None, **kw)
        if i:       # one provenance block per file
            src = "\n".join(ln for ln in src.splitlines() if not ln.startswith("%")) + "\n"
        out.append(src)
    table.footnotes, table.notes, table.uses_posthoc, table.label = saved
    table.tex = "\n".join(out)
    return table.tex


def stacked(top: str, bottom: str, align: str = "c") -> str:
    """Two-line cell: estimate above, interval below in \\scriptsize."""
    return (f"\\begin{{tabular}}[t]{{@{{}}{align}@{{}}}}{top}\\\\[-1pt]"
            f"{{\\scriptsize {bottom}}}\\end{{tabular}}")


def ncols(colspec: str) -> int:
    """Number of columns of a tabular column specification."""
    s = re.sub(r"@\{[^}]*\}", "", colspec)
    s = re.sub(r"[pmb]\{[^}]*\}", "X", s)
    s = re.sub(r">\{[^}]*\}|<\{[^}]*\}", "", s)
    return sum(1 for ch in s if ch in "lcrX")


def _to_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def first_row(df: pd.DataFrame, **eq) -> pd.Series | None:
    """The first row of ``df`` matching all ``column == value`` conditions (None if absent)."""
    m = np.ones(len(df), dtype=bool)
    for k, val in eq.items():
        if k not in df.columns:
            return None
        m &= df[k].isna().to_numpy() if val is None else (df[k] == val).to_numpy()
    sub = df[m]
    return None if sub.empty else sub.iloc[0]


def is_posthoc_row(r: pd.Series | None) -> bool:
    return r is not None and "analysis_status" in r.index and str(r["analysis_status"]) == "post_hoc"


# ----------------------------------------------------------------------------- compile check
def compile_problems(sources: dict[str, str], timeout: int = 300) -> dict[str, list[str]]:
    """Compile each LaTeX table source standalone with ``pdflatex`` (one document per table, in a temporary
    directory) and return ``{name: problems}``: LaTeX errors, overfull boxes wider than 1 pt and floats too
    large for the page.  Returns ``{}`` when pdflatex is not installed."""
    exe = shutil.which("pdflatex")
    if exe is None:
        return {}
    out = {}
    with tempfile.TemporaryDirectory() as td:
        for name, src in sources.items():
            d = Path(td)
            (d / f"{name}.tex").write_text(src)
            doc = d / f"doc_{name}.tex"
            doc.write_text(PREAMBLE + f"\\input{{{name}.tex}}\n\\end{{document}}\n")
            try:
                subprocess.run([exe, "-interaction=nonstopmode", "-halt-on-error", doc.name], cwd=d,
                               capture_output=True, text=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                out[name] = [f"pdflatex timed out after {timeout} s"]
                continue
            log = (d / f"doc_{name}.log").read_text(errors="replace") if (d / f"doc_{name}.log").exists() else ""
            probs = [ln.strip() for ln in log.splitlines() if ln.startswith("! ")]
            for m in re.finditer(r"Overfull \\[hv]box \(([\d.]+)pt too (?:wide|high)\)", log):
                if float(m.group(1)) > 1.0:
                    probs.append(m.group(0))
            if "Float too large" in log:
                probs.append("float too large for the page")
            if not log:
                probs.append("no log written")
            out[name] = probs
    return out
