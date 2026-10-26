r"""Fill the official SAGMB Ethical and Legal Declarations form from the declaration sections of the manuscript.

Adapted from subproject 24 ``paper/r2/declarations/build_declarations.py``.

Usage (from the repository root, after compiling ``main.tex`` and ``supplement.tex`` as in
``paper/sagmb/README.md``)::

    PYTHONPATH=src python paper/sagmb/build_declarations.py
    PYTHONPATH=src python paper/sagmb/build_declarations.py --check
    PYTHONPATH=src python paper/sagmb/build_declarations.py --draft --pdf
    PYTHONPATH=src python paper/sagmb/build_declarations.py --build-dir "$B"

The ``.aux`` files are read where the documents were compiled: in ``paper/sagmb/`` itself (the in-place build of
the README) unless ``--build-dir`` names another directory, such as a temporary copy ``$B`` of ``paper/sagmb/``
compiled there.  The sources are always read from ``paper/sagmb/``.

The first form writes the form and its text rendering, then checks them; ``--check`` only checks (exit code 1 on
any difference).  An open ``\TODO{...}`` marker in a declaration section is an error, and every open marker of
every declaration section is reported in one run; ``--draft`` writes them as "[TODO: ...]" instead, so that the
author can read a draft form (the check still fails until the markers are resolved).  ``--pdf`` also writes a PDF
rendering with pandoc, for a visual check only (not for upload).

Inputs
------
* ``paper/sagmb/declarations/SAGMB_Template_for_Ethical_and_Legal_Declarations.docx``: the blank official
  template (gitignored; the journal's "SAGMB_Template for Ethical and Legal Declarations.docx", ``TEMPLATE_URL``),
  whose SHA-256 must equal ``TEMPLATE_SHA256`` (a filled copy used as the template would carry old answers).
* ``paper/sagmb/main.tex``: the unnumbered sections ``Acknowledgments``, ``Research ethics``, ``Informed consent``,
  ``Author contributions``, ``Use of Large Language Models, AI and Machine Learning Tools``, ``Conflict of
  interest``, ``Research funding`` and ``Data availability`` (``\section*`` with these exact names, in this order;
  ``\input`` files are inlined).  Acknowledgments may be absent: its row is then removed, as the template asks.
  Optional statements of the template (e.g. ``\section*{Software availability}``) may follow Data availability;
  they fill the spare rows at the end of the table.
* ``paper/sagmb/numbers.tex`` and the argument-free macros of the preamble (expanded); ``main.aux`` and the
  ``.aux`` of every ``\externaldocument`` in the build directory (for ``\ref``, ``\eqref``, ``\cref``, ``\Cref``,
  ``\autoref`` and the natbib citation commands).

Output (``paper/sagmb/submission/``, gitignored)
------------------------------------------------
* ``SAGMB_Ethical_and_Legal_Declarations.docx``: the template with the TEXT cell of each declaration row
  replaced by the plain text of the section (one Word paragraph per LaTeX paragraph or list item), in the run
  formatting the template gives that cell (its first run, or the paragraph mark of an empty cell).  Nothing
  else of the template changes.
* ``SAGMB_Ethical_and_Legal_Declarations.txt``: the whole form read back from the saved .docx.

The LaTeX conversion fails loudly: a command it does not know, an undefined label or citation key or a missing
``\input`` file is an error, never silently dropped text.  All declaration sections are converted before the
errors are raised, so one run lists every problem.  ``--check`` rebuilds the form in memory from the
current manuscript and compares every cell (text and run formatting) and the template text outside the table
with the saved .docx, and the .txt with the .docx.
"""
from __future__ import annotations

import argparse
import copy
import io
import os
import re
import shutil
import subprocess
import sys
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from sagmb import common  # noqa: E402

TEMPLATE_NAME = "SAGMB_Template_for_Ethical_and_Legal_Declarations.docx"
TEMPLATE_SHA256 = "03e630787c908d0de7c0cf9450d2ae337831d227bfc731d12817afd9172d742d"   # official file, 2026-10-26
TEMPLATE_URL = ("https://www.degruyterbrill.com/publication/journal_key/SAGMB/downloadAsset/"
                "SAGMB_Template%20for%20Ethical%20and%20Legal%20Declarations.docx")
OUT_STEM = "SAGMB_Ethical_and_Legal_Declarations"
AUTHOR = "Ihor Kendiukhov"

# (template row label prefix, manuscript \section* title, mandatory), in the order of the template
DECLARATIONS = (
    ("Acknowledgments", "Acknowledgments", False),
    ("Research ethics", "Research ethics", True),
    ("Informed consent", "Informed consent", True),
    ("Author contributions", "Author contributions", True),
    ("Use of Large Language Models", "Use of Large Language Models, AI and Machine Learning Tools", True),
    ("Conflict of interest", "Conflict of interest", True),
    ("Research funding", "Research funding", True),
    ("Data availability", "Data availability", True),
)
# optional statements of the template, in its order (label = section title)
OPTIONAL_STATEMENTS = ("Consultant or advisory role", "Role of sponsor", "Employment or leadership", "Honorarium",
                       "Patents", "Other remuneration", "Software availability", "Clinical trial registration")


class DeclarationsError(ValueError):
    """The manuscript, its LaTeX or the template does not have what the form needs.

    ``problems`` lists every problem found (one line each); the message is that line when there is one.
    """

    def __init__(self, message: str, problems: list[str] | None = None):
        problems = list(problems) if problems else [message]
        super().__init__(message)
        self.problems = problems


class OpenTodoError(DeclarationsError):
    """Declaration sections still hold ``\\TODO`` markers (``--draft`` renders them instead)."""


def _collected(cls, problems: list[str], what: str) -> DeclarationsError:
    """One error carrying every problem: the problem itself if there is one, else a count and the list."""
    if len(problems) == 1:
        return cls(problems[0], problems)
    return cls(f"{len(problems)} {what}:\n" + "\n".join(f"  - {p}" for p in problems), problems)


@dataclass(frozen=True)
class Layout:
    """Where the inputs and outputs are; tests point it at temporary directories."""
    paper: Path = common.PAPER
    template: Path = common.PAPER / "declarations" / TEMPLATE_NAME
    out_dir: Path = common.PAPER / "submission"
    main: str = "main"
    template_sha256: str | None = TEMPLATE_SHA256
    build: Path | None = None           # where main.tex was compiled (its .aux files); None: in ``paper``

    @property
    def build_dir(self) -> Path:
        return Path(self.build) if self.build is not None else self.paper

    @property
    def main_tex(self) -> Path:
        return self.paper / f"{self.main}.tex"

    @property
    def docx(self) -> Path:
        return self.out_dir / f"{OUT_STEM}.docx"

    @property
    def txt(self) -> Path:
        return self.out_dir / f"{OUT_STEM}.txt"

    @property
    def pdf(self) -> Path:
        return self.out_dir / f"{OUT_STEM}.pdf"


# ----------------------------------------------------------------------------
# Reading LaTeX
# ----------------------------------------------------------------------------
# A comment eats the rest of its line, the line end and the next line's leading blanks, but not a following
# blank line (which still ends the paragraph).  ``\%`` is not a comment, ``\\%`` is.
_COMMENT_RE = re.compile(r"(?<!\\)((?:\\\\)*)%[^\n]*(?:\n(?![ \t]*\n)[ \t]*)?")


def strip_comments(tex: str) -> str:
    return _COMMENT_RE.sub(lambda m: m.group(1), tex)


def read_tex(path: Path) -> str:
    return strip_comments(Path(path).read_text(encoding="utf-8", errors="replace"))


def _skip_ws(s: str, i: int) -> int:
    while i < len(s) and s[i] in " \t\n":
        i += 1
    return i


def _group(s: str, i: int) -> tuple[str, int]:
    """Content of the balanced ``{...}`` group that starts at ``s[i]`` and the index just after it."""
    if i >= len(s) or s[i] != "{":
        raise DeclarationsError(f"expected '{{' at {s[i:i + 60]!r}")
    depth, j = 0, i
    while j < len(s):
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    raise DeclarationsError(f"unbalanced braces after {s[i:i + 60]!r}")


def _groups(s: str) -> list[str]:
    """The consecutive top-level ``{...}`` groups at the start of ``s``."""
    out, i = [], 0
    while True:
        i = _skip_ws(s, i)
        if i >= len(s) or s[i] != "{":
            return out
        g, i = _group(s, i)
        out.append(g)


def resolve_tex(paper: Path, name: str) -> Path | None:
    """The file ``\\input{name}`` reads when compiling in ``paper`` (paths are relative to the compile directory)."""
    name = name.strip()
    for cand in (name, name + ".tex"):
        p = Path(paper) / cand
        if cand and p.is_file():
            return p
    return None


_INPUT_RE = re.compile(r"\\(input|include|subfile|InputIfFileExists)\s*(?=\{)")


def inline_inputs(tex: str, paper: Path, _depth: int = 0) -> str:
    r"""``tex`` with ``\input``/``\include``/``\InputIfFileExists`` replaced by the (comment-stripped) files.

    A missing ``\input`` file becomes ``\MissingInput{name}``, an error only where it is converted to text.
    """
    if _depth > 20:
        raise DeclarationsError("\\input nesting deeper than 20 (a loop?)")
    out, i = [], 0
    while True:
        m = _INPUT_RE.search(tex, i)
        if not m:
            out.append(tex[i:])
            return "".join(out)
        out.append(tex[i:m.start()])
        name, j = _group(tex, m.end())
        p = resolve_tex(paper, name)
        if m.group(1) == "InputIfFileExists":
            yes_no = []
            for _ in range(2):
                k = _skip_ws(tex, j)
                if k < len(tex) and tex[k] == "{":
                    g, j = _group(tex, k)
                    yes_no.append(g)
            body = inline_inputs(read_tex(p), paper, _depth + 1) if p else ""
            out.append(body + (yes_no[0] if p and yes_no else "") + (yes_no[1] if not p and len(yes_no) > 1 else ""))
        elif p is None:
            out.append(f"\\MissingInput{{{name}}}")
        else:
            body = inline_inputs(read_tex(p), paper, _depth + 1)
            out.append(f"\n\n{body}\n\n" if m.group(1) == "include" else body)
        i = j


def document_body(paper: Path, main: str = "main") -> str:
    """Comment-stripped body of ``main.tex`` (between begin and end document) with its inputs inlined."""
    tex = read_tex(Path(paper) / f"{main}.tex")
    if "\\begin{document}" in tex:
        tex = tex.split("\\begin{document}", 1)[1]
    return inline_inputs(tex.split("\\end{document}", 1)[0], paper)


_DEF_RE = re.compile(r"\\(?:newcommand|renewcommand|providecommand)\*?\s*(?:\{\s*\\([A-Za-z@]+)\s*\}|\\([A-Za-z@]+))"
                     r"|\\def\s*\\([A-Za-z@]+)")


def parse_macros(tex: str) -> dict[str, str]:
    """Argument-free macro definitions (``\\newcommand{\\x}{...}``, ``\\def\\x{...}``) as name -> raw body."""
    out = {}
    for m in _DEF_RE.finditer(tex):
        name = m.group(1) or m.group(2) or m.group(3)
        i = _skip_ws(tex, m.end())
        if i >= len(tex) or tex[i] != "{":      # takes arguments ([n] or #1): not expandable as text
            continue
        try:
            out[name], _ = _group(tex, i)
        except DeclarationsError:
            continue
    return out


@dataclass
class Refs:
    """What the .aux files say: label -> its groups (number, page, title, ...), cleveref types, citations."""
    labels: dict[str, list[str]] = field(default_factory=dict)
    types: dict[str, str] = field(default_factory=dict)
    cites: dict[str, list[str]] = field(default_factory=dict)
    prefixes: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)


def parse_aux(path: Path, prefix: str = "", refs: Refs | None = None, labels_only: bool = False) -> Refs:
    """Labels (``\\newlabel``, with the ``@cref`` types) and natbib ``\\bibcite`` entries of an .aux file."""
    refs = Refs() if refs is None else refs
    path = Path(path)
    if not path.is_file() or str(path) in refs.sources:
        return refs
    refs.sources.append(str(path))
    if prefix and prefix not in refs.prefixes:
        refs.prefixes.append(prefix)
    txt = path.read_text(encoding="utf-8", errors="replace")
    for m in re.finditer(r"\\newlabel\{([^}]*)\}\s*(?=\{)", txt):
        try:
            parts = _groups(_group(txt, m.end())[0])
        except DeclarationsError:
            continue
        name = m.group(1)
        if not parts:
            continue
        if name.endswith("@cref"):
            t = re.match(r"\[([^\]]*)\]", parts[0])
            if t:
                refs.types[prefix + name[:-5]] = t.group(1)
        elif "@" not in name:
            refs.labels[prefix + name] = parts
    if not labels_only:
        for m in re.finditer(r"\\bibcite\{([^}]*)\}\s*(?=\{)", txt):
            try:
                content = _group(txt, m.end())[0]
            except DeclarationsError:
                continue
            refs.cites[m.group(1)] = _groups(content) or [content]
    for m in re.finditer(r"\\@input\{([^}]*)\}", txt):              # aux files of \include'd parts
        parse_aux(path.parent / m.group(1), prefix, refs, labels_only)
    return refs


@dataclass
class TexContext:
    macros: dict[str, str] = field(default_factory=dict)
    refs: Refs = field(default_factory=Refs)
    capitalise: bool = False            # cleveref [capitalise]: \cref prints "Figure" instead of "figure"
    numeric_cites: bool = False         # natbib [numbers]
    allow_todo: bool = False            # render \TODO{x} as "[TODO: x]" (draft form) instead of failing
    todos: list[str] = field(default_factory=list)      # the \TODO texts rendered under allow_todo


def load_context(paper: Path, main: str = "main", build_dir: Path | None = None) -> TexContext:
    """Macros (preamble and ``numbers.tex``) and .aux information for converting ``main.tex`` text.

    The sources are read in ``paper``, the .aux files in ``build_dir`` (default ``paper``: an in-place build).
    """
    paper = Path(paper)
    build_dir = Path(build_dir) if build_dir is not None else paper
    tex = read_tex(paper / f"{main}.tex")
    pre = tex.split("\\begin{document}", 1)[0] if "\\begin{document}" in tex else ""
    macros = parse_macros(inline_inputs(pre, paper))
    if (paper / "numbers.tex").is_file():
        macros.update(parse_macros(read_tex(paper / "numbers.tex")))
    refs = parse_aux(build_dir / f"{main}.aux")
    for m in re.finditer(r"\\externaldocument\s*(?:\[([^\]]*)\])?\s*\{([^}]*)\}", pre):
        parse_aux(build_dir / f"{m.group(2).strip()}.aux", m.group(1) or "", refs, labels_only=True)
    cap = bool(re.search(r"\\usepackage\s*\[[^\]]*capitali[sz]e[^\]]*\]\s*\{cleveref\}", pre))
    num = bool(re.search(r"\\usepackage\s*\[[^\]]*\bnumbers\b[^\]]*\]\s*\{natbib\}", pre))
    return TexContext(macros, refs, cap, num)


# ----------------------------------------------------------------------------
# LaTeX -> plain text
# ----------------------------------------------------------------------------
_ACCENTS = {'"': "\u0308", "'": "\u0301", "`": "\u0300", "^": "\u0302", "~": "\u0303", "=": "\u0304",
            ".": "\u0307", "c": "\u0327", "v": "\u030c", "u": "\u0306", "H": "\u030b", "k": "\u0328",
            "r": "\u030a", "d": "\u0323", "b": "\u0331"}
_GREEK = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi pi rho sigma tau upsilon "
          "phi chi psi omega").split()
_SYMBOLS = {
    "ldots": "\u2026", "dots": "\u2026", "textellipsis": "\u2026", "textendash": "\u2013", "textemdash": "\u2014",
    "textquoteleft": "\u2018", "textquoteright": "\u2019", "textquotedblleft": "\u201c",
    "textquotedblright": "\u201d", "textbullet": "\u2022", "textdegree": "\u00b0", "texttimes": "\u00d7",
    "textmu": "\u00b5", "S": "\u00a7", "P": "\u00b6", "textsection": "\u00a7", "copyright": "\u00a9",
    "textregistered": "\u00ae", "texttrademark": "\u2122", "euro": "\u20ac", "pounds": "\u00a3",
    "ss": "\u00df", "o": "\u00f8", "O": "\u00d8", "aa": "\u00e5", "AA": "\u00c5", "ae": "\u00e6",
    "AE": "\u00c6", "oe": "\u0153", "OE": "\u0152", "l": "\u0142", "L": "\u0141", "i": "\u0131",
    "LaTeX": "LaTeX", "TeX": "TeX", "textbar": "|", "textless": "<", "textgreater": ">", "slash": "/",
    "textperiodcentered": "\u00b7", "checkmark": "\u2713",
    # math
    "times": "\u00d7", "pm": "\u00b1", "mp": "\u2213", "le": "\u2264", "leq": "\u2264", "ge": "\u2265",
    "geq": "\u2265", "ne": "\u2260", "neq": "\u2260", "approx": "\u2248", "sim": "\u223c", "simeq": "\u2243",
    "cdot": "\u00b7", "infty": "\u221e", "to": "\u2192", "rightarrow": "\u2192", "leftarrow": "\u2190",
    "in": "\u2208", "ell": "\u2113", "partial": "\u2202", "prime": "\u2032", "circ": "\u2218",
    "mid": "|", "vert": "|", "lvert": "|", "rvert": "|", "log": "log", "exp": "exp", "ln": "ln",
    "min": "min", "max": "max", "Delta": "\u0394", "Gamma": "\u0393", "Lambda": "\u039b", "Omega": "\u03a9",
    "Phi": "\u03a6", "Pi": "\u03a0", "Psi": "\u03a8", "Sigma": "\u03a3", "Theta": "\u0398",
    "varepsilon": "\u03b5", "vartheta": "\u03d1", "varphi": "\u03c6",
    # spacing
    "quad": " ", "qquad": " ", "enspace": " ", "thinspace": " ", "nobreakspace": " ", "newline": " ",
    "linebreak": " ", "par": "\n\n",
}
_SYMBOLS.update({g: unicodedata.lookup(f"GREEK SMALL LETTER {g.upper()}".replace("LAMBDA", "LAMDA"))
                 for g in _GREEK})
_PROTECTED_SYMBOLS = {"textasciitilde": "~", "textbackslash": "\\", "textasciicircum": "^",
                      "textunderscore": "_", "textbraceleft": "{", "textbraceright": "}", "textdollar": "$",
                      "textpercent": "%", "textampersand": "&", "textnumbersign": "#"}
_DROP = set("""noindent indent clearpage cleardoublepage newpage pagebreak nopagebreak medskip smallskip bigskip
    centering raggedright raggedleft relax protect hfill vfill sloppy fussy FloatBarrier phantomsection
    nolinenumbers linenumbers leavevmode ignorespaces unskip null displaystyle textstyle left right big Big bigl
    bigr Bigl Bigr nobreak allowbreak frenchspacing normalsize small footnotesize scriptsize tiny large Large
    normalfont bfseries itshape ttfamily rmfamily sffamily upshape mdseries scshape em selectfont maketitle""".split())
_KEEP_ARG = ("emph textbf textit textsc textrm textsf texttt textup textnormal textmd textsl mbox hbox text mathrm "
             "mathit mathbf mathsf mathtt mathnormal mathcal mathbb ensuremath underline uline operatorname "
             "boldsymbol bm").split()
_DROP_ARG = "label vspace hspace phantom hphantom vphantom index glossary nocite linelabel".split()
_SECOND_ARG = "textcolor colorbox foreignlanguage hyperlink".split()      # \cmd{x}{text} -> text
_SUP = str.maketrans("0123456789+-=()ni\u2212", "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079"
                                               "\u207a\u207b\u207c\u207d\u207e\u207f\u2071\u207b")
_SUB = str.maketrans("0123456789+-=()aeoxijruvhklmnpst",
                     "\u2080\u2081\u2082\u2083\u2084\u2085\u2086\u2087\u2088\u2089\u208a\u208b\u208c\u208d\u208e"
                     "\u2090\u2091\u2092\u2093\u1d62\u2c7c\u1d63\u1d64\u1d65\u2095\u2096\u2097\u2098\u2099\u209a"
                     "\u209b\u209c")
_SUP_OK = set("0123456789+-=()ni\u2212")
_SUB_OK = set("0123456789+-=()aeoxijruvhklmnpst")

# label prefix -> cleveref counter, when the .aux has no @cref type; counter -> (singular, plural)
_PREFIX_TYPES = {"fig": "figure", "tab": "table", "tbl": "table", "sec": "section", "ssec": "section",
                 "subsec": "section", "app": "appendix", "eq": "equation", "eqn": "equation", "thm": "theorem",
                 "prop": "proposition", "lem": "lemma", "cor": "corollary", "def": "definition", "rem": "remark",
                 "ex": "example", "alg": "algorithm", "ass": "assumption"}
_TYPE_NAMES = {"figure": ("Figure", "Figures"), "table": ("Table", "Tables"), "section": ("Section", "Sections"),
               "subsection": ("Section", "Sections"), "subsubsection": ("Section", "Sections"),
               "paragraph": ("Section", "Sections"), "appendix": ("Appendix", "Appendices"),
               "subappendix": ("Appendix", "Appendices"), "equation": ("Equation", "Equations"),
               "theorem": ("Theorem", "Theorems"), "proposition": ("Proposition", "Propositions"),
               "lemma": ("Lemma", "Lemmas"), "corollary": ("Corollary", "Corollaries"),
               "definition": ("Definition", "Definitions"), "remark": ("Remark", "Remarks"),
               "example": ("Example", "Examples"), "assumption": ("Assumption", "Assumptions"),
               "algorithm": ("Algorithm", "Algorithms"), "enumi": ("item", "items")}
_CITE_CMDS = ("cite", "citet", "citep", "Citet", "Citep", "citealt", "citealp", "citeauthor", "Citeauthor",
              "citeyear", "citeyearpar")
_REF_CMDS = ("ref", "eqref", "pageref", "nameref", "cref", "Cref", "autoref")
TODO_MACROS = ("TODO", "todo")          # the manuscript's markers for items the author must still complete


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _sub_cmd(t: str, names, nargs: int, fn, nopt: int = 0) -> str:
    """Replace every ``\\name*[opt]..{arg}..`` (balanced braces) by ``fn(name, star, opts, args)``."""
    pat = re.compile(r"\\(" + "|".join(map(re.escape, names)) + r")(?![A-Za-z@])(\*?)")
    out, i = [], 0
    while True:
        m = pat.search(t, i)
        if not m:
            out.append(t[i:])
            return "".join(out)
        j, opts = m.end(), []
        while len(opts) < nopt:
            k = _skip_ws(t, j)
            e = t.find("]", k) if k < len(t) and t[k] == "[" else -1
            if e < 0:
                break
            opts.append(t[k + 1:e])
            j = e + 1
        args = []
        for _ in range(nargs):
            k = _skip_ws(t, j)
            if k >= len(t) or t[k] != "{":
                raise DeclarationsError(f"\\{m.group(1)} without its argument at {t[m.start():m.start() + 60]!r}")
            g, j = _group(t, k)
            args.append(g)
        out.append(t[i:m.start()])
        out.append(fn(m.group(1), m.group(2), opts, args))
        i = j


def _ungroup(t: str) -> str:
    """Drop grouping braces ``{x}`` (as in ``K{\\"o}nig`` or ``12{,}345``) that are not a command's argument."""
    def rep(m):
        if re.search(r"\\[A-Za-z@]+\*?\s*$|\]\s*$", t[max(0, m.start() - 40):m.start()]):
            return m.group(0)
        return m.group(1)
    return re.sub(r"\{([^{}\\]*)\}", rep, t)


def _script(s: str, table, ok: set, mark: str, protect) -> str:
    s = s.strip()
    if s and set(s) <= ok:
        return s.translate(table)
    return protect(mark + (s if len(s) == 1 else f"({s})"))


def tex_to_paragraphs(tex: str, ctx: TexContext | None = None, strict: bool = True) -> list[str]:
    """Plain-text paragraphs of a LaTeX fragment (blank lines, ``\\par`` and list items separate paragraphs).

    ``strict`` raises ``DeclarationsError`` on anything not converted (unknown command, stray brace, undefined
    label or citation); otherwise such leftovers are dropped (used for word counts only).
    """
    keep: list[str] = []
    return [_restore(p, keep) for p in _convert(tex, ctx or TexContext(), strict, keep)]


def _restore(s: str, keep: list[str]) -> str:
    while "\x00" in s:
        s = re.sub(r"\x00(\d+)\x00", lambda m: keep[int(m.group(1))], s)
    return s


def _convert(tex: str, ctx: TexContext, strict: bool, keep: list[str]) -> list[str]:
    """Paragraphs with literal snippets (URLs, escaped characters) still as placeholders into ``keep``."""
    def protect(s: str) -> str:
        keep.append(s)
        return f"\x00{len(keep) - 1}\x00"

    miss = re.search(r"\\MissingInput\{([^}]*)\}", tex)
    if miss and strict:
        raise DeclarationsError(f"\\input{{{miss.group(1)}}}: file not found")
    t = strip_comments(re.sub(r"\\MissingInput\{[^}]*\}", "", tex))
    t = re.sub(r"\\verb\*?([^A-Za-z\s])(.*?)\1", lambda m: protect(m.group(2)), t)

    if ctx.macros:      # number and preamble macros, expanded until none is left (they may nest)
        mpat = re.compile(r"\\(" + "|".join(sorted(map(re.escape, ctx.macros), key=len, reverse=True))
                          + r")(?![A-Za-z@])(?:\{\}|[ \t]*)")
        for _ in range(20):
            new = mpat.sub(lambda m: ctx.macros[m.group(1)], t)
            if new == t:
                break
            t = new
        else:
            raise DeclarationsError("macro expansion does not terminate (a macro defined through itself?)")

    def todo(name, star, opts, args):
        short = " ".join(args[0].split())
        short = short if len(short) <= 120 else short[:119] + "\u2026"
        if strict and not ctx.allow_todo:
            raise OpenTodoError(f"open \\{name}{{{short}}}: resolve it in the manuscript (or build a draft with "
                                "--draft)")
        ctx.todos.append(f"\\{name}{{{short}}}")
        return f"[TODO: {args[0]}]"

    t = _sub_cmd(t, TODO_MACROS, 1, todo, nopt=1)
    t = re.sub(r"\\\\\*?(?:\s*\[[^\]]*\])?", " ", t)                       # forced line break
    t = re.sub(r"\\([%&#_${}])", lambda m: protect(m.group(1)), t)          # escaped characters

    def url(name, star, opts, args):
        u = re.sub(r"\\([%#_&~])", r"\1", args[0].strip())
        return protect(("https://doi.org/" + u) if name == "doi" else u)

    t = _sub_cmd(t, ("url", "nolinkurl", "path", "doi"), 1, url)

    def href(name, star, opts, args):
        u = re.sub(r"\\([%#_&~])", r"\1", args[0].strip())
        label = _restore(" ".join(_convert(args[1], ctx, strict, keep)), keep)
        bare = lambda s: re.sub(r"^(https?://|mailto:)", "", s).rstrip("/")   # noqa: E731
        if bare(label) == bare(u) or ("/" in bare(label) and bare(u).endswith("/" + bare(label))):
            return protect(re.sub(r"^mailto:", "", u))          # the link text is the address (or its DOI part)
        return protect(f"{label} ({re.sub(r'^mailto:', '', u)})")

    t = _sub_cmd(t, ("href",), 2, href)

    def cite(name, star, opts, args):
        keys = [k.strip() for k in args[0].split(",") if k.strip()]
        ents = []
        for k in keys:
            if k not in ctx.refs.cites:
                if strict:
                    read = ", ".join(ctx.refs.sources) or "none read"
                    raise DeclarationsError(f"citation {k!r} not in the .aux ({read}; compile main.tex first, "
                                            "and pass --build-dir when it was compiled in a copy)")
                ents.append(["?", "?", "?"])
            else:
                ents.append(ctx.refs.cites[k])
        pre, post = (opts + ["", ""])[:2] if len(opts) == 2 else ("", opts[0] if opts else "")
        pre, post = pre.strip(), post.strip()
        if ctx.numeric_cites or any(len(e) < 3 for e in ents):
            s = "[" + ", ".join(e[0] for e in ents) + (f", {post}" if post else "") + "]"
            return (pre + " " if pre else "") + s
        auth = [(e[3] if star and len(e) > 3 and e[3].strip("{} ") else e[2]) for e in ents]
        if name[0] == "C":
            auth[0] = auth[0][:1].upper() + auth[0][1:]
        year = [e[1] for e in ents]
        base = name.lower()
        if base in ("cite", "citet"):
            parts = [f"{a} ({y}{', ' + post if post and i == len(ents) - 1 else ''})"
                     for i, (a, y) in enumerate(zip(auth, year))]
            return "; ".join(parts)
        if base in ("citep", "citealp"):
            inner = "; ".join(f"{a}, {y}" for a, y in zip(auth, year))
            inner = (pre + " " if pre else "") + inner + (f", {post}" if post else "")
            return f"({inner})" if base == "citep" else inner
        if base == "citealt":
            return "; ".join(f"{a} {y}" for a, y in zip(auth, year))
        if base == "citeauthor":
            return _join(auth)
        return ("({})" if base == "citeyearpar" else "{}").format(", ".join(year))

    t = _sub_cmd(t, _CITE_CMDS, 1, cite, nopt=2)

    def label_parts(k: str) -> list[str]:
        if k not in ctx.refs.labels:
            if strict:
                raise DeclarationsError(f"label {k!r} not in the .aux ({', '.join(ctx.refs.sources) or 'none read'};"
                                        " compile main.tex first, and pass --build-dir when it was compiled in a "
                                        "copy)")
            return ["??", "??", "??"]
        return ctx.refs.labels[k] + ["", "", ""]

    def kind_of(k: str) -> str:
        if k in ctx.refs.types:
            return ctx.refs.types[k]
        base = k.split(":", 1)[0] if ":" in k else ""
        for p in ctx.refs.prefixes:
            base = base[len(p):] if base.startswith(p) else base
        return _PREFIX_TYPES.get(base.lower(), "")

    def ref(name, star, opts, args):
        keys = [k.strip() for k in args[0].split(",") if k.strip()]
        if name in ("ref", "eqref", "pageref", "nameref"):
            idx = {"ref": 0, "eqref": 0, "pageref": 1, "nameref": 2}[name]
            s = ", ".join(label_parts(k)[idx] for k in keys)
            return f"({s})" if name == "eqref" else s
        groups: list[tuple[str, list[str]]] = []
        for k in keys:
            kind, num = kind_of(k), label_parts(k)[0]
            if kind not in _TYPE_NAMES:
                if strict:
                    raise DeclarationsError(f"\\{name}{{{k}}}: unknown kind of label (no cleveref type in the .aux "
                                            "and no known prefix such as fig:, tab:, sec:, eq:)")
                kind = "section"
            num = f"({num})" if kind == "equation" else num
            if groups and groups[-1][0] == kind:
                groups[-1][1].append(num)
            else:
                groups.append((kind, [num]))
        words = []
        for gi, (kind, nums) in enumerate(groups):
            w = _TYPE_NAMES[kind][0 if len(nums) == 1 else 1]
            if not ctx.capitalise and (name == "cref" or gi > 0):
                w = w.lower()
            words.append(f"{w} {_join(nums)}")
        return _join(words)

    t = _sub_cmd(t, _REF_CMDS, 1, ref)

    # lists: one paragraph per item
    lst = re.compile(r"\\begin\{(itemize|enumerate|description)\}(?:\s*\[[^\]]*\])?"
                     r"((?:(?!\\begin\{(?:itemize|enumerate|description)\}).)*?)\\end\{\1\}", re.S)

    def items(m):
        out = []
        for n, it in enumerate(re.split(r"\\item(?![A-Za-z])", m.group(2))[1:], start=1):
            lab = re.match(r"\s*\[([^\]]*)\]", it)
            body = it[lab.end():] if lab else it
            mark = (lab.group(1).strip() + (":" if m.group(1) == "description" else "")) if lab else \
                ("\u2022" if m.group(1) == "itemize" else f"{n}.")
            out.append(f"{mark} {body.strip()}")
        return "\n\n" + "\n\n".join(out) + "\n\n"

    for _ in range(10):
        new = lst.sub(items, t)
        if new == t:
            break
        t = new
    t = re.sub(r"\\(?:begin|end)\{(?:center|flushleft|flushright|quote|quotation)\}", "\n\n", t)

    accent = re.compile(r"\\([\"'`^~=.])\s*(?:\{\s*(\\[ij](?![A-Za-z])|[A-Za-z])\s*\}|(\\[ij](?![A-Za-z])|[A-Za-z]))"
                        r"|\\([cvuHkrdb])(?:\s*\{\s*(\\[ij](?![A-Za-z])|[A-Za-z])\s*\}|\s+([A-Za-z]))")

    def acc(m):
        mark = m.group(1) or m.group(4)
        base = next(g for g in (m.group(2), m.group(3), m.group(5), m.group(6)) if g)
        base = base[1] if base.startswith("\\") else base
        return unicodedata.normalize("NFC", base + _ACCENTS[mark])

    def symbol(m):
        name = m.group(1)
        if name in _PROTECTED_SYMBOLS:
            return protect(_PROTECTED_SYMBOLS[name])
        if name in _SYMBOLS:
            return _SYMBOLS[name]
        if name in _DROP:
            return ""
        return m.group(0)

    for _ in range(20):                 # nested constructs resolve from the outside in, so repeat to a fixed point
        old = t
        t = accent.sub(acc, t)
        t = _sub_cmd(t, _KEEP_ARG, 1, lambda n, s, o, a: a[0])
        t = _sub_cmd(t, _DROP_ARG, 1, lambda n, s, o, a: "")
        t = _sub_cmd(t, ("addcontentsline",), 3, lambda n, s, o, a: "")
        t = _sub_cmd(t, _SECOND_ARG, 2, lambda n, s, o, a: a[1])
        t = _sub_cmd(t, ("hyperref",), 1, lambda n, s, o, a: a[0], nopt=1)
        t = _sub_cmd(t, ("textsuperscript",), 1, lambda n, s, o, a: _script(a[0], _SUP, _SUP_OK, "^", protect))
        t = _sub_cmd(t, ("textsubscript",), 1, lambda n, s, o, a: _script(a[0], _SUB, _SUB_OK, "_", protect))
        t = re.sub(r"\\([A-Za-z]+)(?![A-Za-z])(?:\{\}|[ \t]*)", symbol, t)
        t = re.sub(r"\^\{([^{}]*)\}|\^([A-Za-z0-9])",
                   lambda m: _script(m.group(1) if m.group(1) is not None else m.group(2), _SUP, _SUP_OK, "^",
                                     protect), t)
        t = re.sub(r"_\{([^{}]*)\}|_([A-Za-z0-9])",
                   lambda m: _script(m.group(1) if m.group(1) is not None else m.group(2), _SUB, _SUB_OK, "_",
                                     protect), t)
        t = _ungroup(t)
        if t == old:
            break

    t = re.sub(r"\$\$?|\\[()\[\]]", "", t)                                 # math delimiters
    t = re.sub(r"\\[ ,;:>]", " ", t)
    t = re.sub(r"\\[!@/\-]", "", t)
    t = t.replace("~", " ")
    t = t.replace("---", "\u2014").replace("--", "\u2013")
    t = t.replace("``", "\u201c").replace("''", "\u201d").replace("`", "\u2018")

    left = re.findall(r"\\[A-Za-z@]+\*?|\\.|[{}$^_&#]", t)
    if left and strict:
        snippet = re.sub(r"\x00\d+\x00", "\u2026", " ".join(t.split()))[:200]
        raise DeclarationsError(f"unconverted LaTeX {sorted(set(left))} in: {snippet!r}")
    if left:
        t = re.sub(r"\\[A-Za-z@]+\*?|\\.|[{}$]", "", t)

    paras = (re.sub(r"[ \t\r\n\f\v]+", " ", p).strip() for p in re.split(r"\n[ \t]*\n", t))
    return [p for p in paras if p]


# ----------------------------------------------------------------------------
# The declaration sections of the manuscript
# ----------------------------------------------------------------------------
_SECTION_RE = re.compile(r"\\section(\*?)\s*(?=\{)")
_END_RE = re.compile(r"\\section\*?\s*\{|\\appendix(?![A-Za-z])|\\bibliography\s*\{|\\bibliographystyle\s*\{"
                     r"|\\begin\{thebibliography\}|\\printbibliography(?![A-Za-z])|\\end\{document\}")


def unnumbered_sections(body: str) -> list[tuple[str, str]]:
    """(title, content) of every ``\\section*`` of the body, up to the next section, appendix or bibliography."""
    out = []
    for m in _SECTION_RE.finditer(body):
        if not m.group(1):
            continue
        title, j = _group(body, m.end())
        e = _END_RE.search(body, j)
        out.append((" ".join(title.split()), body[j:e.start() if e else len(body)]))
    return out


def manuscript_statements(layout: Layout | None = None, draft: bool = False) -> dict[str, list[str]]:
    """Template row label -> paragraphs of plain text, mandatory rows first, then the optional statements.

    Every section is converted before anything is raised: a ``DeclarationsError`` lists all conversion problems
    (and the open markers); with open ``\\TODO`` markers only, an ``OpenTodoError`` lists every marker.
    ``draft`` keeps them as visible "[TODO: ...]" text instead.
    """
    layout = layout or Layout()
    if not layout.main_tex.is_file():
        raise DeclarationsError(f"{layout.main_tex} not found")
    if not layout.build_dir.is_dir():
        raise DeclarationsError(f"build directory {layout.build_dir} not found")
    ctx = load_context(layout.paper, layout.main, layout.build_dir)
    ctx.allow_todo = True               # collect the markers of all sections; raised below unless draft
    secs = unnumbered_sections(document_body(layout.paper, layout.main))
    titles = [t for t, _ in secs]
    if "Acknowledgements" in titles:
        raise DeclarationsError("use the template's spelling \\section*{Acknowledgments}, not 'Acknowledgements'")
    wanted = [title for _, title, _ in DECLARATIONS] + list(OPTIONAL_STATEMENTS)
    found = [(t, c) for t, c in secs if t in wanted]
    dup = sorted({t for t, _ in found if titles.count(t) > 1})
    if dup:
        raise DeclarationsError(f"declaration sections given more than once: {dup}")
    order = [wanted.index(t) for t, _ in found]
    if order != sorted(order):
        raise DeclarationsError(f"declaration sections not in the template order: {[t for t, _ in found]}")
    body = dict(found)
    missing = [title for _, title, mandatory in DECLARATIONS if mandatory and title not in body]
    if missing:
        raise _collected(DeclarationsError, [f"\\section*{{{t}}} not found in {layout.main_tex.name}"
                                             for t in missing], "declaration sections missing")
    rows = [(label, title) for label, title, _ in DECLARATIONS if title in body]
    rows += [(title, title) for title in OPTIONAL_STATEMENTS if title in body]
    out, errors, todos = {}, [], []
    for label, title in rows:
        ctx.todos = []
        try:
            paras = tex_to_paragraphs(body[title], ctx)
        except DeclarationsError as e:
            errors += [f"\\section*{{{title}}}: {p}" for p in e.problems]
            paras = None
        # markers are replaced before any other conversion step, so a section that fails later has them all
        todos += [f"\\section*{{{title}}}: open {t}" for t in ctx.todos]
        if paras is None:
            continue
        if not paras:
            errors.append(f"\\section*{{{title}}} is empty")
        out[label] = paras
    if errors:
        raise _collected(DeclarationsError, errors + todos, "problems in the declaration sections")
    if todos and not draft:
        raise _collected(OpenTodoError, todos, "open \\TODO markers in the declaration sections (resolve them in "
                                               "the manuscript, or build a draft with --draft)")
    return out


# ----------------------------------------------------------------------------
# The Word form
# ----------------------------------------------------------------------------
_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_TRACKED = ("ins", "del", "moveFrom", "moveTo", "rPrChange")


def _q(tag: str) -> str:
    return f"{{{_W}}}{tag}"


def _table(doc):
    for t in doc.tables:
        if t.rows and [c.text.strip() for c in t.rows[0].cells][:2] == ["STATEMENT", "TEXT"]:
            return t
    raise DeclarationsError("declarations table (STATEMENT | TEXT) not found in the template")


def _label_rows(table, prefix: str) -> list:
    return [r for r in table.rows[1:] if r.cells[0].text.strip().startswith(prefix)]


def _run_format(cell):
    """The rPr a new run of ``cell`` takes: that of its first run, else that of its first paragraph mark."""
    for r in cell._tc.iter(_q("r")):
        rpr = r.find(_q("rPr"))
        return copy.deepcopy(rpr) if rpr is not None else None
    p = cell._tc.find(_q("p"))
    ppr = p.find(_q("pPr")) if p is not None else None
    rpr = ppr.find(_q("rPr")) if ppr is not None else None
    if rpr is None:
        return None
    rpr = copy.deepcopy(rpr)
    for tag in _TRACKED:
        for el in rpr.findall(_q(tag)):
            rpr.remove(el)
    return rpr


def _set_cell(cell, paragraphs: list[str], rpr) -> None:
    """Replace the paragraphs of ``cell`` by one paragraph per text, each with the first paragraph's pPr and ``rpr``."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    tc = cell._tc
    ps = tc.findall(_q("p"))
    ppr = ps[0].find(_q("pPr")) if ps else None
    for p in ps:
        tc.remove(p)
    for text in paragraphs:
        p = OxmlElement("w:p")
        if ppr is not None:
            p.append(copy.deepcopy(ppr))
        r = OxmlElement("w:r")
        if rpr is not None:
            r.append(copy.deepcopy(rpr))
        t = OxmlElement("w:t")
        t.set(qn("xml:space"), "preserve")
        t.text = text
        r.append(t)
        p.append(r)
        tc.append(p)


def fill(template: Path, statements: dict[str, list[str]]):
    """The template (a python-docx Document) with the statements in the TEXT cells of their rows."""
    import docx
    doc = docx.Document(str(template))
    table = _table(doc)
    rows = []
    for label, _title, _mandatory in DECLARATIONS:
        hits = _label_rows(table, label)
        if len(hits) != 1:
            raise DeclarationsError(f"template: expected one row starting with {label!r}, found {len(hits)}")
        rows.append((label, hits[0]))
    last = max(i for i, r in enumerate(table.rows) if any(r._tr is h._tr for _, h in rows))
    spare = [r for r in table.rows[last + 1:] if not any(c.text.strip() for c in r.cells)]
    proto = copy.deepcopy(spare[-1]._tr) if spare else None
    for label, row in rows:
        if label in statements:
            _set_cell(row.cells[1], statements[label], _run_format(row.cells[1]))
        else:       # optional Acknowledgments not in the manuscript: remove the row, as the template asks
            table._tbl.remove(row._tr)
    for label in (k for k in statements if k in OPTIONAL_STATEMENTS):
        if spare:
            row = spare.pop(0)
        elif proto is not None:
            table._tbl.append(copy.deepcopy(proto))
            row = table.rows[-1]
        else:
            raise DeclarationsError("template: no spare row for the optional statements")
        _set_cell(row.cells[0], [label], _run_format(row.cells[0]))
        _set_cell(row.cells[1], statements[label], _run_format(row.cells[1]))
    return doc


def read_back(path: Path) -> dict[str, list[str]]:
    """Row label -> TEXT-cell paragraphs of a filled form."""
    import docx
    table = _table(docx.Document(str(path)))
    out = {}
    for r in table.rows[1:]:
        lab = r.cells[0].text.strip()
        key = next((k for k, _t, _m in DECLARATIONS if lab.startswith(k)), lab if lab in OPTIONAL_STATEMENTS else None)
        if key:
            out[key] = [p.text for p in r.cells[1].paragraphs]
    return out


def render_text(path: Path) -> str:
    """Plain-text rendering of the whole form: the template text, then the table (label | text)."""
    import docx
    d = docx.Document(str(path))
    lines = [p.text for p in d.paragraphs if p.text.strip()] + [""]
    for r in _table(d).rows:
        cells = [[p.text for p in c.paragraphs] for c in r.cells]
        lines.append(" | ".join("\n\t".join(c) for c in cells))
    return "\n".join(lines) + "\n"


def _signature(doc) -> tuple:
    """Body text and, per table cell, the pPr and the (rPr, text) of every run, canonically serialised."""
    from lxml import etree

    def c14n(el):
        return b"" if el is None else etree.tostring(el, method="c14n", exclusive=True)

    rows = []
    for r in _table(doc).rows:
        rows.append(tuple(tuple((c14n(p.find(_q("pPr"))),
                                 tuple((c14n(run.find(_q("rPr"))), "".join(x.text or "" for x in run.iter(_q("t"))))
                                       for run in p.iter(_q("r"))))
                                for p in c._tc.findall(_q("p")))
                          for c in r.cells))
    return tuple(p.text for p in doc.paragraphs), tuple(rows)


def template_problems(layout: Layout) -> list[str]:
    if not layout.template.is_file():
        return [f"template {layout.template} missing: download the official form ({TEMPLATE_URL}) and copy it there"]
    if layout.template_sha256:
        h = common.sha256_file(layout.template)
        if h != layout.template_sha256:
            return [f"template {layout.template.name} is not the official blank form (SHA-256 {h[:12]}... != "
                    f"{layout.template_sha256[:12]}...); copy the file from {TEMPLATE_URL}"]
    return []


def build(layout: Layout | None = None, pdf: bool = False, draft: bool = False) -> Path:
    """Write the filled form and its text rendering; return the .docx path.

    ``draft`` writes open ``\\TODO`` markers as "[TODO: ...]" (``check`` then still fails on them).
    """
    layout = layout or Layout()
    probs = template_problems(layout)
    if probs:
        raise DeclarationsError(probs[0])
    doc = fill(layout.template, manuscript_statements(layout, draft=draft))
    doc.core_properties.last_modified_by = AUTHOR
    doc.core_properties.modified = datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)
    common.ensure_dir(layout.out_dir)
    tmp = layout.docx.with_name(layout.docx.name + ".tmp")
    doc.save(str(tmp))
    os.replace(tmp, layout.docx)
    tmp = layout.txt.with_name(layout.txt.name + ".tmp")
    tmp.write_text(render_text(layout.docx), encoding="utf-8")
    os.replace(tmp, layout.txt)
    if pdf:
        _render_pdf(layout)
    return layout.docx


def _render_pdf(layout: Layout) -> str:
    """PDF rendering with pandoc for a visual check; returns a status line (never raises)."""
    engine = next((e for e in ("xelatex", "lualatex", "pdflatex") if shutil.which(e)), None)
    if not shutil.which("pandoc") or engine is None:
        return "pandoc or a LaTeX engine not found: no PDF rendering"
    r = subprocess.run(["pandoc", str(layout.docx), "-o", str(layout.pdf), f"--pdf-engine={engine}",
                        "-V", "geometry:margin=2.5cm"], capture_output=True, text=True)
    return f"PDF rendering: {'written' if r.returncode == 0 else 'failed: ' + r.stderr.strip()[:200]}"


def check(layout: Layout | None = None) -> list[str]:
    """Problems of the saved form against the current manuscript (empty list: the form matches)."""
    import docx
    layout = layout or Layout()
    probs = template_problems(layout)
    if probs:
        return probs
    try:
        want = manuscript_statements(layout)
        expected = fill(layout.template, want)
    except DeclarationsError as e:
        probs = [f"manuscript: {p}" for p in e.problems]
        want = expected = None
    if not layout.docx.is_file():
        return [f"{layout.docx.name} missing (run build_declarations.py without --check)"] + probs
    if want is None:
        return probs
    got = read_back(layout.docx)
    for k in list(want) + [k for k in got if k not in want]:
        if want.get(k) != got.get(k):
            probs.append(f"{k}: the form differs from the manuscript\n   form:       {got.get(k)!r}\n"
                         f"   manuscript: {want.get(k)!r}")
    buf = io.BytesIO()
    expected.save(buf)
    buf.seek(0)
    exp_body, exp_rows = _signature(docx.Document(buf))
    new_body, new_rows = _signature(docx.Document(str(layout.docx)))
    if exp_body != new_body:
        probs.append("template text outside the table changed")
    if len(exp_rows) != len(new_rows):
        probs.append(f"table has {len(new_rows)} rows, expected {len(exp_rows)}")
    else:
        labels = [r.cells[0].text.strip() for r in _table(docx.Document(str(layout.docx))).rows]
        for i, (a, b) in enumerate(zip(exp_rows, new_rows)):
            if a != b:
                probs.append(f"table row {i} ({labels[i][:40]!r}): text or run formatting differs from the template "
                             "filled with the manuscript text")
    if not layout.txt.is_file():
        probs.append(f"{layout.txt.name} missing")
    elif layout.txt.read_text(encoding="utf-8") != render_text(layout.docx):
        probs.append(f"{layout.txt.name} is not the read-back of the current .docx")
    return probs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fill the SAGMB Ethical and Legal Declarations form from main.tex.")
    ap.add_argument("--check", action="store_true", help="only check the saved form against the manuscript")
    ap.add_argument("--pdf", action="store_true", help="also write a PDF rendering (pandoc) for a visual check")
    ap.add_argument("--draft", action="store_true",
                    help="write open \\TODO markers as '[TODO: ...]' instead of failing (the check still fails)")
    ap.add_argument("--template", type=Path, help="use this template file (skips the SHA-256 check)")
    ap.add_argument("--build-dir", type=Path,
                    help="directory where main.tex and supplement.tex were compiled (their .aux files are read "
                         "there; default: paper/sagmb itself)")
    a = ap.parse_args(argv)
    if a.build_dir is not None and not a.build_dir.is_dir():
        ap.error(f"--build-dir {a.build_dir}: not a directory")
    kw: dict = {}
    if a.template is not None:
        kw.update(template=a.template, template_sha256=None)
    if a.build_dir is not None:
        kw["build"] = a.build_dir.resolve()
    layout = Layout(**kw)
    if not a.check:
        try:
            build(layout, draft=a.draft)
        except DeclarationsError as e:
            for p in e.problems:
                print(f"[declarations] ERROR: {p}")
            print(f"[declarations] {layout.docx.name} not written ({len(e.problems)} problem(s))")
            return 1
        if a.pdf:
            print("[declarations]", _render_pdf(layout))
    probs = check(layout)
    for p in probs:
        print("[declarations]", p)
    print(f"[declarations] {layout.docx}: {'OK' if not probs else f'{len(probs)} problem(s)'}")
    return 1 if probs else 0


if __name__ == "__main__":
    sys.exit(main())
