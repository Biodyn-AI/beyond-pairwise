"""Manuscript checker for ``paper/sagmb/``: number binding, wording, and the SAGMB format rules.

    cd repo && PYTHONPATH=src python -m sagmb.make_paper_assets check          # this checker + numbers.tex current
    cd repo && PYTHONPATH=src python -m sagmb.paper_assets.checker [--paper DIR]  # this checker only

:func:`check_paper` returns a list of :class:`Problem` (``file:line: [kind] message``); an empty list means the
manuscript passes.  The literal-number scanner is adapted from subproject 24
``src/r2/paper_assets/prose_numbers.py``; the format rules follow the SAGMB Instructions for Authors
(``planning/sagmb_audit_20261026/guidelines.md``).

Files: the manuscript is ``main.tex``; the prose is ``sec_*.tex`` (``sec_abstract.tex`` holds the abstract;
without it the ``abstract`` environment of ``main.tex`` is used); the supplement is ``supplement.tex`` (with
``supp_*.tex``); ``numbers.tex`` holds the macros (``prose_numbers.py``); ``references.tex`` is the curated
reference list, of which ``bibliography.py`` writes the per-document lists ``references_<doc>.tex``.  Before
the manuscript is started (no ``main.tex`` and no ``sec_*.tex``) only the macro definitions are checked.

Rules (problem kinds)
---------------------
``literal-number``  a digit that is not allowed in the files of :data:`LITERAL_GLOBS` (``sec_*.tex``,
                    ``supp_*.tex``; ``supplement.tex`` from ``\\begin{document}``; ``main.tex`` after the abstract,
                    i.e. the declarations and the appendices) or in the abstract: numbers are ``\\nName{}`` macros.
                    Allowed: the integers 0-3 inside an inline or display math expression (other equation
                    constants need a :data:`MATH_ALLOW` entry; a lone ``$3$`` is a count); years in a date
                    (``2026-10-26``, ``October 2026``) or an author-year citation context (``Fosdick et al.\\
                    (2018)``, or a surname and year followed directly by ``\\cite...``; others need a
                    :data:`YEAR_ALLOW` entry: ``Kidney 2048 cells`` or ``the cap (2000)`` are result numbers);
                    interval levels (``95\\% confidence interval``, ``90\\% CI``); arguments of reference,
                    citation, label, input, url and layout commands; macro definitions (``\\newcommand``);
                    lengths (``2pt``); the identifiers of :data:`IDENT_ALLOW` (digits glued to letters, e.g.
                    ``C1``, ``M2``, ``SHA-256``) and the literals of :data:`ALLOW`.  Decimals with a leading dot
                    (``r = .37``) are numbers too.
``literal-ref``     ``Figure 2``, ``Table S3``, ``Section 4``, ...: use ``\\ref``/``\\cref``.
``forbidden-word``  a word of :data:`FORBIDDEN` (scGPT*, foundation model, in silico, ablat*, intervention,
                    causal, drive/drives/driven/driving/drove, regulat* as an inferred property, orthogonal,
                    variance explained, RNA velocity, review-history words: reviewer, referee, revised/revision,
                    previous/earlier version, in response to, we now) in any manuscript file or wording macro.
                    Allowed: the phrases of :data:`PHRASE_ALLOW` (``regulatory network``, ``transcriptional
                    regulator``, reference names, ``data-driven``), the entries of :data:`WORD_ALLOW` (the
                    declarations), the words a macro declares (``allow_words``; only the TOST outcome macro may
                    say "orthogonal"), and, for words marked ``intro_context``, a sentence of ``sec_intro.tex``
                    that cites prior work (``\\cite...``).
``abstract``        more than 200 words after macro expansion (macros expanded from ``numbers.tex``; an
                    inline-math span or a citation counts as one word), or no abstract.
``keywords``        not 3-6 keywords (``\\noindent\\textbf{Keywords:} a; b; c`` or ``\\keywords{...}``).
``footnote``        ``\\footnote``, ``\\footnotemark``, ``\\footnotetext`` or ``\\thanks`` (SAGMB: avoid footnotes;
                    table notes use ``textable``).
``equation``        an unnumbered display (``equation*``, ``align*``, ..., ``$$``, ``\\[``, ``eqnarray``), an
                    ``align`` whose every line is ``\\nonumber``, or a numbered display not preceded and followed
                    by a separator line (SAGMB: "Insert a blank line before and after each equation"): a blank
                    source line, or a line holding only ``%``, which keeps the source rule without ending the
                    paragraph (no indent after the display).
``float-order``     a figure or table first cited before a lower-numbered one, or never cited (citations inside
                    floats do not count; ``\\ContinuedFloat`` parts share the number of the first part).
``running-head``    no running head (``\\noindent\\textbf{Running head:} ...``) or more than 75 characters.
``corresponding``   no asterisk marking the corresponding author (in ``\\author{...}`` when present), no
                    "Corresponding author" statement, or no e-mail address on the title page.
``affiliation``     the title page does not name the "University of Tuebingen" (any encoding of the
                    umlaut: ``\\"u``, ``\\"{u}``, ``{\\"u}``, a Unicode u-umlaut, ``ue``) or "Germany".
``placeholder``     ``TODO``, ``TBD``, ``FIXME``, ``\\pending{``, ``\\todo{`` or ``??`` in any manuscript file or in
                    ``references.tex`` (macro definitions such as ``\\providecommand{\\TODO}`` excepted).
``macro-undefined`` a ``\\nName``/``\\wName`` macro used but not defined in ``numbers.tex``.
``macro-unused``    a defined macro, not marked ``[helper]``, that no manuscript file uses (manuscript started).
``uncited-reference``  an entry that the reference list input by ``main.tex`` or ``supplement.tex`` prints but
                    that document (with its inputs) never cites (``bibliography.py``; manuscript started).
``citation-undefined`` a ``\\cite`` key of a document that its reference list does not print.
``references-stale``   a generated ``references_<doc>.tex`` that the document inputs is not current
                    (``python -m sagmb.make_paper_assets refs``).
``missing-file``    ``main.tex`` missing once the manuscript is started, or an ``\\input`` file missing.

Allow-lists
-----------
Each allow-list entry carries its reason.  :data:`ALLOW`, :data:`YEAR_ALLOW` and :data:`MATH_ALLOW` entries are
``(file or '*', regex, reason)``: the literal is allowed where it is matched by a capturing group of the regex
on its (comment-stripped) line.  :data:`IDENT_ALLOW` entries are ``(full-token regex, reason)``.
:data:`WORD_ALLOW` entries are ``(file glob, word key, regex, reason)``: the hit is allowed where the regex
match on its line covers it.  Extend the lists in this module, with the reason, rather than rewording a
sentence to dodge the checker.
"""
from __future__ import annotations

import argparse
import fnmatch
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from . import style as S

MAIN_TEX = "main.tex"
ABSTRACT_TEX = "sec_abstract.tex"
INTRO_TEX = "sec_intro.tex"
SUPPLEMENT_TEX = "supplement.tex"
PROSE_GLOB = "sec_*.tex"
# Files whose literal numbers are rejected (the abstract is added wherever it lives).  A file with a preamble is
# scanned from \begin{document}; main.tex from the end of the abstract (declarations and appendices), because
# its title page holds the address and the ORCID (literal_region).
LITERAL_GLOBS = ("sec_*.tex", "supp_*.tex", SUPPLEMENT_TEX, MAIN_TEX)
DEFINITION_FILES = ("numbers.tex", "letter_numbers.tex")
# not prose of the paper: macro definitions, reference lists (checked by bibliography.problems), cover and
# response letters
SCAN_EXCLUDE = ("numbers.tex", "letter_numbers.tex", "references*.tex", "*.bbl", "cover_letter*.tex",
                "letter_*.tex", "response*.tex")
ABSTRACT_MAX_WORDS = 200
KEYWORDS_RANGE = (3, 6)
RUNNING_HEAD_MAX = 75

MACRO_RE = re.compile(r"\\([nw][A-Z][A-Za-z]*)")
LATEX_CLASH = {"nLeftarrow", "nLeftrightarrow", "nRightarrow", "nVdash", "nVDash"}   # amssymb commands


@dataclass(frozen=True, order=True)
class Problem:
    file: str
    line: int
    kind: str
    message: str

    def __str__(self) -> str:
        return f"{self.file}:{self.line}: [{self.kind}] {self.message}"


# ============================================================================= allow-lists
ALLOW: list[tuple[str, str, str]] = [
    ("*", r"(?<![\d.])(90|95|99)\\%(?=(?:~|\s|-)*(?:[A-Za-z]+(?:~|\s|-)+){0,3}?(?:confidence|credible|prediction|"
          r"tolerance|intervals?|CIs?|limits?|bands?)\b)", "interval level (90/95/99% intervals)"),
    ("*", r"(?:19|20)\d\d-(\d\d)-(\d\d)", "month and day of an ISO date"),
    ("*", r"(?<![\w.])(10)x(?:~|\s)+[35]'", "assay vendor name (10x Genomics)"),
    ("*", r"(?<![\w.])10x(?:~|\s)+([35])'", "assay chemistry (10x 3' or 5')"),
    ("*", r"arXiv(?::|~|\s)+(\d{4}\.\d{4,5})", "arXiv identifier"),
    ("*", r"\bTRRUST(?:~|\s)+version(?:~|\s)+(2)\b", "resource version (TRRUST version 2, data availability)"),
    (MAIN_TEX, r"\bClaude(?:~|\s)+(?:Opus|Sonnet|Haiku|Fable)(?:~|\s)+(\d+(?:\.\d+)?)\b",
     "model name and version in the AI-use declaration (SAGMB template asks for the model)"),
]
# Years outside a date or author-year citation context need an entry: (file or '*', regex with the year as
# group 1, reason).  A bare four-digit number such as "2000 cells", "Kidney 2048 cells" or "the cap (2000)" is a
# result number, not a year.
YEAR_ALLOW: list[tuple[str, str, str]] = [
    (MAIN_TEX, r"\bsince(?:~|\s)+((?:19|20)\d\d)\b", "data availability: the year since which an upstream file is "
     "unchanged"),
]
# Digits glued to letters in running text (full-token regexes); every other such token ("Q20", "x0.37") is a
# violation.
IDENT_ALLOW: list[tuple[str, str]] = [
    (r"C[1-4]", "components C1-C4"),
    (r"P[1-9]", "propositions P1-P9"),
    (r"M[0-9]b?", "method ladder of C1 (M0, M0b, M2-O, M2-L)"),
    (r"N[1-9]b?", "graph nulls of C3 (N1, N1b, N3, N3b)"),
    (r"E[1-9][ab]?", "edge and pair sets (E1, E2, E4, E5a, E5b)"),
    (r"S[0-9]", "simulation scenarios (S0-S5)"),
    (r"F[12]", "freeze points F1, F2"),
    (r"G[0-4]|G-A[1-9]", "decision gates"),
    (r"CR[0-3]", "cluster-robust variance estimators (CR2)"),
    (r"v[1-9]", "assay and resource versions (10x 3' v3, TRRUST v2)"),
    (r"log1p", "transform name"),
    (r"CP10k", "normalisation name (counts per 10,000)"),
    (r"Smart-seq2", "assay name"),
    (r"SHA-256", "hash algorithm of the input checksums"),
    (r"IRF4|PRDM1|XBP1", "gene symbols named in the real-data example"),
    # the extension that shared.wording_rule names for the licensed sentences (F1, before their guards)
    (r"M1[0-3]", "the C2 methods M10 to M13"),
    (r"M7c", "the cell-half form of M7 (C2)"),
    (r"AT[12]", "the alveolar type 1 and type 2 cell states of the AT2-to-AT1 lineage"),
    (r"A[1-4]", "the arm-A cells of the C3 simulation"),
    (r"CD[48]", "cell-type names of the annotation (CD4- and CD8-positive alpha-beta T cells)"),
    (r"P-pig50", "the fixed-split comparator of the C4 simulation, defined in its methods table (tabS_assoc_methods)"),
]
# Equation constants in inline or display math other than the integers 0-3: (file or '*', regex, reason).
_N = r"n(?:_\{?[A-Za-z]+\}?)?"            # n, n_b, n_{l}: a cell count with an optional index
MATH_ALLOW: list[tuple[str, str, str]] = [
    ("*", r"(1\.06)\s*/\s*\(?\s*" + _N + r"\s*-\s*3\b|\\frac\s*\{\s*(1\.06)\s*\}\s*\{\s*" + _N + r"\s*-\s*3\s*\}",
     "constant of the Fieller-Hartley-Pearson variance of the Fisher-z Spearman correlation, 1.06/(n - 3)"),
    ("sec_methods_cond.tex", r"\\leq\s*(1\.06)\b",
     "upper end of the variance factor f of a rank correlation, 1 <= f <= 1.06 (the same Fieller constant)"),
    ("*", r"(?<![\d.])(10)\s*\^\s*\{?\s*(4)\s*\}?",
     "scale factor 10^4 of the log normalization log(1 + 10^4 Y / l) (counts per 10,000)"),
    ("*", r"t_\{\s*\\nu\s*,\s*(?:\\,\s*)?(0\.975)\s*\}", "quantile t_{nu, 0.975} of a two-sided 95% t interval"),
    ("sec_methods_motifs.tex", r"\\tfrac\{1\}\{(6)\}\\operatorname\{tr\}|2T_2\+(6)T_3|\{(6)\\langle d\\rangle\^\{3\}\}",
     "graph-counting constants: Tri = tr(A^3)/6, FFL = 2 T_2 + 6 T_3, and the 6 of the configuration-model "
     "expected triangle count"),
    ("sec_methods_leadlag.tex", r"\\frac\{g-1\}\{(100)\}\\quad\(g=1,\\dots,(101)\)|-\\Lambda\+(0\.01)|\bG=(101)\b",
     "evaluation grid of the lead-lag statistics fixed by the frozen plan: 101 points, step (1 - Lambda)/100, lags "
     "in steps of 0.01"),
    ("supp_assoc.tex", r"\\frac\{1\}\{(4)\}\\operatorname\{E\}|\\frac\{E\^X_1\+E\^X_2\}\{(4)\}|\\frac\{\\sigma_X\^2\}\{(4)W_1W_2\}",
     "algebra of the expected squared split difference (factor 1/4)"),
    # Constants of the simulation generators, stated in the generators' display equations of the supplement
    # (the data-generating code of sagmb.sim.*: dgp.py, design.py, generator.py): design parameters of the
    # simulation, not results.
    ("supp_assoc.tex", r"Q_e=(0\.5)Z_e\+(0\.75)\^\{1/2\}|\\delta=(0\.3)\b|Q_e\+(0\.3)\\,\\nu",
     "nuisance-covariate generator of the C4 simulation (sim/assoc/dgp.py: Q_ON_Z, G_ON_NU)"),
    ("supp_leadlag.tex", r"\\mathrm\{Beta\}\((0\.6),\\,(1\.6)\)|V_\{\\text\{mild\}\}=(0\.25)|"
     r"V_\{\\text\{strong\}\}=(0\.60)|N\(0,\\,(0\.3)\^2\)|\\text\{size \}(5)\b",
     "C2 generator: time density, donor-confounding targets, donor and fluctuation sd, negative binomial size "
     "(sim/leadlag/dgp.py, design.py)"),
    ("supp_leadlag.tex", r"\\text\{ receives \}(0\.5)|\+(0\.5)\\,\\varepsilon_i\+\\sqrt\{(0\.75)\}|"
     r"K\\in\\\{(0\.2),\\,(0\.8)\\\}|\\delta\\in\\\{(0\.02),\\,(0\.05),\\,(0\.10)\\\}|"
     r"1/g\\in\\\{(0\.02),\\,(0\.05)\\\}|\{(0\.5)\^4\+z_X|\\text\{plus\}\\ (0\.5)\\,e\^\{-d/(0\.02)\}",
     "C2 generator: the target mechanisms (couplings, Hill constants, delays, within-cell coupling)"),
    ("supp_motifs.tex", r"(?<![\d.])(15)\|T\||(1\.5)\|T\||U\((0\.[3-4]),(0\.[89])\)|P\(s=\+1\)=(0\.7)|"
     r"\\mu_\{c\(i\)\}\+(0\.5)\\,\\eta_i|probability \}\s*(0\.[38])|N\(0,(0\.[23])\^\{2\}|"
     r"\\alpha_j\+(0\.7)\\,x_\{ij\}",
     "C3 generator: arc counts and weights, programs, loadings, donor effects, count slope (sim/motifs/generator.py)"),
]

# ============================================================================= forbidden words


@dataclass(frozen=True)
class Word:
    key: str
    pattern: str                 # case-insensitive regex
    intro_context: bool          # allowed in sec_intro.tex in a sentence with a citation
    reason: str


_REVIEW_HISTORY = (r"\breviewers?\b|\breferee(?:s|d)?\b|\brevis(?:e[ds]?|ions?|ing)\b|"
                   r"\b(?:previous|earlier)[\s~]+(?:versions?|submissions?|drafts?|manuscripts?)\b|"
                   r"\bin[\s~]+response[\s~]+to\b|\bwe[\s~]+now\b")
FORBIDDEN: list[Word] = [
    Word("scGPT", r"\bscGPT\w*", False, "the paper contains no scGPT analysis (decision g0_reframe)"),
    Word("foundation model", r"\bfoundation[\s~-]+models?\b", False, "no foundation-model analysis (g0_reframe)"),
    Word("in silico", r"\bin[\s~-]+silico\b", False, "legacy framing (retired, ret_scgpt)"),
    Word("ablat*", r"\bablat\w*", False, "legacy framing (retired, ret_scgpt)"),
    Word("intervention", r"\binterventions?\b|\binterventional\b", True, "no intervention data are analysed"),
    Word("causal", r"\bcausal\w*|\bcausation\b", True, "co-expression statistics do not show causation"),
    Word("drive*", r"\bdr(?:ive[sn]?|iving|ove)\b", False, "causal verb"),
    Word("regulat*", r"\bregulat\w*", True, "regulation is not inferred from co-expression"),
    Word("orthogonal", r"\borthogonal\w*", False,
         "only the TOST outcome macro may say 'orthogonal' (ret_orthogonality_figure)"),
    Word("variance explained", r"\bvariance[\s~]+explained\b|\bexplained[\s~]+variance\b", False,
         "no variance decomposition of that kind is estimated"),
    Word("RNA velocity", r"\bRNA[\s~-]+velocity\b", True, "no velocity is estimated (ret_claims)"),
    Word("review history", _REVIEW_HISTORY, False,
         "the paper reads as a first submission (the declarations may name the AI-assisted audit of the author's "
         "earlier manuscript: WORD_ALLOW)"),
]
# Phrases in which a forbidden word names a source or a field, not an inferred property.
PHRASE_ALLOW: dict[str, list[tuple[str, str]]] = {
    "regulat*": [
        (r"\b(?:gene[\s~-]+)?regulatory[\s~-]+networks?\b", "field name (gene regulatory network)"),
        (r"\btranscriptional[\s~-]+regulators?\b", "TF class name"),
        (r"\bregulatory[\s~-]+references?\b", "the curated references (CollecTRI, DoRothEA, TRRUST)"),
        (r"\b(?:without|no|with|plus|and|absent|present)[\s~]+(?:simulated[\s~]+)?regulation\b|\b[Rr]egulation[\s~]+(?:at|is)\b"
         r"|\bnothing[\s~]+is[\s~]+regulated\b|\bregulatory[\s~]+graph\b",
         "regulation as the simulated truth of a scenario (a design parameter, not an inference)"),
        (r"Transcriptional[\s~]+Regulatory[\s~]+Relationships[\s~]+Unraveled[\s~]+by[\s~]+Sentence-based[\s~]+Text"
         r"[\s~]+mining", "reference name (TRRUST)"),
    ],
    "drive*": [(r"\bdata[\s~-]+driven\b", "methodological adjective (data-driven), not a causal claim")],
}
# (file glob, word key, regex covering the hit on its line, reason).  The declarations of main.tex (SAGMB
# template: Acknowledgments, Use of Large Language Models ...) describe how the AI agents were used, including a
# referee-style critique of the plan and an audit of the author's earlier manuscript; the paper text does not.
WORD_ALLOW: list[tuple[str, str, str, str]] = [
    (MAIN_TEX, "review history", r"critiqued[\s~]+that[\s~]+plan[\s~]+as[\s~]+a[\s~]+statistical[\s~]+referee",
     "Acknowledgments: an agent critiqued the analysis plan in the role of a statistical referee"),
    (MAIN_TEX, "review history", r"searched[\s~]+for[\s~]+potential[\s~]+referees",
     "Acknowledgments: AI-assisted search for potential referees (declared AI use)"),
    (MAIN_TEX, "review history", r"literature[\s~]+and[\s~]+referee[\s~]+search",
     "AI-use declaration: the literature and referee search"),
    (MAIN_TEX, "review history", r"(?:audited|audit[\s~]+of)[\s~]+an[\s~]+earlier[\s~]+version[\s~]+of[\s~]+the"
     r"[\s~]+manuscript", "declarations: the AI-assisted audit of the author's earlier manuscript"),
    (MAIN_TEX, "review history", r"\bthe[\s~]+author[\s~]+(?:\w+[\s~]+){0,3}revised\b",
     "AI-use declaration: the author's own editing of the text (the template asks for the author's role)"),
    ("*motifs.tex", "regulat*", r"\bregulat\w*",
     "motif simulations: regulation is the planted truth of a scenario (a design parameter), never inferred"),
]

PLACEHOLDER_RE = re.compile(r"\bTODO\b|\bTBD\b|\bFIXME\b|\\pending\{|\\todo\{|\?\?")
FOOTNOTE_RE = re.compile(r"\\(?:footnote|footnotemark|footnotetext|thanks)(?![A-Za-z])")
LITREF_RE = re.compile(r"\b(?:Figures?|Figs?\.|Tables?|Tab\.|Sections?|Sects?\.|Equations?|Eqs?\.|Appendix|"
                       r"Appendices|Propositions?|Lemmas?|Theorems?|Corollar(?:y|ies)|Algorithms?)(?:~|\s)+\(?S?\d+")

# ============================================================================= masking helpers
DISPLAY_ENVS = ("equation", "equation*", "align", "align*", "gather", "gather*", "multline", "multline*",
                "flalign", "flalign*", "alignat", "alignat*", "eqnarray", "eqnarray*", "displaymath")
NUMBERED_ENVS = ("equation", "align", "gather", "multline", "flalign", "alignat")
# command -> number of mandatory arguments that are blanked (up to two optional [..] arguments are blanked too)
ARG_CMDS = {
    "label": 1, "ref": 1, "cref": 1, "Cref": 1, "eqref": 1, "autoref": 1, "pageref": 1, "vref": 1, "labelcref": 1,
    "crefrange": 2, "Crefrange": 2, "hyperref": 0,
    "cite": 1, "citet": 1, "citep": 1, "citealp": 1, "citealt": 1, "citeauthor": 1, "citeyear": 1,
    "citeyearpar": 1, "Citet": 1, "Citep": 1, "nocite": 1,
    "input": 1, "include": 1, "InputIfFileExists": 1, "url": 1, "href": 1, "doi": 1, "includegraphics": 1,
    "externaldocument": 1, "graphicspath": 1, "begin": 1, "end": 1, "hypersetup": 1, "usepackage": 1,
    "documentclass": 1, "captionsetup": 1, "bibliographystyle": 1, "bibliography": 1, "setcounter": 2,
    "addtocounter": 2, "setlength": 2, "addtolength": 2, "vspace": 1, "hspace": 1, "color": 1, "textcolor": 1,
    "definecolor": 3, "rule": 2, "linespread": 1, "multicolumn": 1,     # multicolumn: the column count
}
# environments whose further mandatory arguments (column specs, widths, the column count of alignat) are blanked
TABULAR_ENVS = {"tabular": 1, "tabular*": 2, "tabularx": 2, "array": 1, "longtable": 1, "minipage": 1,
                "alignat": 1, "alignat*": 1}
_ARG_PAT = re.compile(r"\\(" + "|".join(sorted(ARG_CMDS, key=len, reverse=True)) + r")(?![A-Za-z])\*?")
_DEF_PAT = re.compile(r"\\(?:newcommand|renewcommand|providecommand|DeclareMathOperator|DeclareRobustCommand)"
                      r"(?![A-Za-z])\*?|\\def(?=\\)")
# a number: digits (with {,} thousands groups and decimals), or a decimal with a leading dot (".37", "p < .05")
NUM_RE = re.compile(r"(?<![A-Za-z_^\\\d.])(\d+(?:\{,\}\d{3})*(?:\.\d+)?|\.\d+)")
GLUED_RE = re.compile(r"(?<![A-Za-z0-9_\\])([A-Za-z][A-Za-z\-]*\d[A-Za-z0-9.]*(?:-\d[A-Za-z0-9.]*)?)")
LENGTH_RE = re.compile(r"\s*(\\textwidth|\\linewidth|\\columnwidth|\\textheight|pt\b|cm\b|mm\b|em\b|ex\b|in\b)")
MONTHS = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
# capitalised words that start a sentence and are not an author name ("Of 2000 cells" is a count)
_NOT_AUTHORS = {"In", "Of", "On", "At", "By", "For", "From", "With", "To", "The", "A", "An", "And", "Or", "Only",
                "All", "About", "Over", "Under", "After", "Before", "Since", "Until", "Between", "Among", "Each",
                "Every", "Some", "Many", "Most", "Here", "We", "These", "This", "Those", "Of", "Up", "Across",
                "Within", "Without", "Below", "Above", "Around", "Nearly", "Almost", "Exactly", "Approximately"}


def strip_comments(text: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in text.split("\n"))


def _mask(s: str, a: int, b: int) -> str:
    return s[:a] + re.sub(r"[^\n]", " ", s[a:b]) + s[b:]


def _brace_end(s: str, i: int) -> int | None:
    """Index after the brace group starting at ``s[i] == '{'`` (None if there is none)."""
    if i >= len(s) or s[i] != "{":
        return None
    depth = 0
    while i < len(s):
        if s[i] == "\\":
            i += 2
            continue
        depth += {"{": 1, "}": -1}.get(s[i], 0)
        i += 1
        if depth == 0:
            return i
    return len(s)


def _skip_ws(s: str, i: int) -> int:
    while i < len(s) and s[i] in " \t":
        i += 1
    return i


def _opt_args(s: str, i: int, n: int = 2) -> int:
    for _ in range(n):
        j = _skip_ws(s, i)
        if j < len(s) and s[j] == "[":
            k = s.find("]", j)
            if k < 0:
                break
            i = k + 1
        else:
            break
    return i


def mask_args(text: str) -> str:
    """Blank the arguments of reference, citation, input, url, structure and layout commands."""
    out, pos = text, 0
    while True:
        m = _ARG_PAT.search(out, pos)
        if not m:
            return out
        name, i = m.group(1), _opt_args(out, m.end())
        env = None
        for k in range(ARG_CMDS[name]):
            j = _skip_ws(out, i)
            e = _brace_end(out, j)
            if e is None:
                break
            if name == "begin" and k == 0:
                env = out[j + 1:e - 1].strip()
            i = e
        if env in TABULAR_ENVS:
            i = _opt_args(out, i, 1)
            for _ in range(TABULAR_ENVS[env]):
                e = _brace_end(out, _skip_ws(out, i))
                if e is None:
                    break
                i = e
        out = _mask(out, m.start(), i)
        pos = max(i, m.start() + 1)


def mask_definitions(text: str) -> str:
    """Blank macro definitions (``\\newcommand{\\x}[2]{...}``, ``\\def\\x#1{...}``, ...)."""
    out, pos = text, 0
    while True:
        m = _DEF_PAT.search(out, pos)
        if not m:
            return out
        i = _skip_ws(out, m.end())
        if i < len(out) and out[i] == "{":
            i = _brace_end(out, i) or len(out)
        elif i < len(out) and out[i] == "\\":
            mm = re.match(r"\\(?:[A-Za-z]+|.)", out[i:])
            i += mm.end() if mm else 1
        while i < len(out) and out[i] == "#":            # \def parameter text
            i += 2
        i = _opt_args(out, i)
        e = _brace_end(out, _skip_ws(out, i))
        i = e if e is not None else i
        out = _mask(out, m.start(), i)
        pos = max(i, m.start() + 1)


def display_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) offsets of the display-math regions of a comment-stripped text (the environments of
    :data:`DISPLAY_ENVS`, ``\\[ ... \\]`` and ``$$ ... $$``); the inline-math rule applies inside them."""
    spans = []
    for env in DISPLAY_ENVS:
        pat = re.compile(r"\\begin\{" + re.escape(env) + r"\}.*?\\end\{" + re.escape(env) + r"\}", re.S)
        spans += [(m.start(), m.end()) for m in pat.finditer(text)]
    spans += [(m.start(), m.end()) for m in re.finditer(r"(?<!\\)\\\[.*?(?<!\\)\\\]", text, re.S)]
    spans += [(m.start(), m.end()) for m in re.finditer(r"\$\$.*?\$\$", text, re.S)]
    return sorted(spans)


def _math_spans(line: str) -> list[tuple[int, int]]:
    """Inline math spans ``$...$`` and ``\\(...\\)`` of one line (start, end)."""
    spans, i, start = [], 0, None
    while i < len(line):
        if line[i] == "\\":
            if line[i + 1:i + 2] == "(" and start is None:
                start = i
            elif line[i + 1:i + 2] == ")" and start is not None:
                spans.append((start, i + 2))
                start = None
            i += 2
            continue
        if line[i] == "$":
            if start is None:
                start = i
            else:
                spans.append((start, i + 1))
                start = None
        i += 1
    return spans


def _allowed(fname: str, line: str, pos: int, lit: str, rules) -> str | None:
    for f, rx, reason in rules:
        if f not in ("*", fname):
            continue
        for m in re.finditer(rx, line):
            for g in range(1, (m.lastindex or 0) + 1):
                if m.group(g) == lit and m.start(g) == pos:
                    return reason
    return None


_SURNAME = r"[A-Z][A-Za-z\-]+(?:'s)?"
_GAP = r"(?:~|\s|\\ )*"


def _year_ok(fname: str, line: str, pos: int, lit: str) -> bool:
    """A four-digit 19xx/20xx literal in running text is a year only in a date or an author-year citation
    context; ``line`` is the comment-stripped line before masking (a following ``\\cite`` is still visible)."""
    end = pos + len(lit)
    before, after = line[:pos], line[end:]
    if re.match(r"-\d\d(?:-\d\d)?\b", after) or re.search(r"\d\d-$", before):
        return True                                            # ISO date 2026-01-08
    if re.search(MONTHS + r"(?:~|\s)+(?:\d{1,2},?(?:~|\s)+)?$", before):
        return True                                            # 8 January 2026 / January 2026
    if re.search(r"\S(?:~|\s)+et(?:~|\s)+al\." + _GAP + r",?" + _GAP + r"\(?$", before):
        return True                                            # Fosdick et al. 2018, (Milo et al., 2002)
    sur = re.search(r"\b(" + _SURNAME + r")(?:(?:~|\s)+(?:and|\\&)(?:~|\s)+" + _SURNAME + r")?,?" + _GAP + r"\(?$",
                    before)
    if sur and sur.group(1) not in _NOT_AUTHORS and re.match(r"[a-z]?\)?[,;]?" + _GAP + r"\\[Cc]ite", after):
        return True                                            # Bradley (1978) \citep{bradley1978}
    return _allowed(fname, line, pos, lit, YEAR_ALLOW) is not None


def _line_spans(spans: list[tuple[int, int]], start: int, end: int) -> list[tuple[int, int]]:
    """The parts of absolute ``spans`` on the line ``[start, end)``, relative to the line."""
    return [(max(a, start) - start, min(b, end) - start) for a, b in spans if a < end and b > start]


# ============================================================================= literal numbers
def scan_literals(fname: str, text: str, line_offset: int = 0) -> list[Problem]:
    """Literal numbers and literal cross-references in one prose text."""
    stripped = strip_comments(text)
    raw_lines = stripped.split("\n")
    clean = mask_args(mask_definitions(stripped))            # both masks keep every character position
    display = display_spans(stripped)
    out, line_start = [], 0
    for ln_no, (raw_ln, ln) in enumerate(zip(raw_lines, clean.split("\n")), start=1 + line_offset):
        dspans = _line_spans(display, line_start, line_start + len(ln))
        line_start += len(ln) + 1
        ctx = raw_ln.strip()[:100]
        work = MACRO_RE.sub(lambda m: " " * len(m.group(0)), ln)
        inline_src = work
        for a, b in dspans:                                  # inline spans are looked for outside displays
            inline_src = inline_src[:a] + " " * (b - a) + inline_src[b:]
        spans = _math_spans(inline_src)
        work = re.sub(r"\\[A-Za-z]+", lambda m: " " * len(m.group(0)), work)     # command names
        covered = []
        for m in LITREF_RE.finditer(work):
            covered.append((m.start(), m.end()))
            out.append(Problem(fname, ln_no, "literal-ref", f"'{m.group(0)}': use \\ref or \\cref | {ctx}"))
        glued, ident = [], []                                # digits glued to letters; allowed identifiers
        for m in GLUED_RE.finditer(work):
            tok, pos = m.group(1).rstrip(".-"), m.start(1)
            if any(a < pos < b for a, b in spans) or any(a <= pos < b for a, b in dspans + covered):
                continue
            if any(re.fullmatch(rx, tok) for rx, _ in IDENT_ALLOW) or _allowed(fname, ln, pos, tok, ALLOW):
                ident.append((pos, pos + len(tok)))
                continue
            glued.append(Problem(fname, ln_no, "literal-number", f"'{tok}': digits glued to letters (not in "
                                                                 f"IDENT_ALLOW) | {ctx}"))
        for m in NUM_RE.finditer(work):
            lit, pos = m.group(1), m.start(1)
            if any(a <= pos < b for a, b in covered + ident):
                continue
            in_display = any(a <= pos < b for a, b in dspans)
            span = None if in_display else next(((a, b) for a, b in spans if a < pos < b), None)
            in_math = in_display or span is not None
            if re.fullmatch(r"(19|20)\d\d", lit) and not in_math and _year_ok(fname, raw_ln, pos, lit):
                continue
            if LENGTH_RE.match(ln, m.end(1)):
                continue
            if in_math and re.fullmatch(r"[0-3]", lit):
                if in_display:
                    continue                          # an equation constant of a display
                body = re.sub(r"[\s{}]|\\[,;!]", "", work[span[0] + 1:span[1] - 1])
                if body.strip("$()\\") != lit:
                    continue                          # an equation constant inside an expression; "$3$" is a count
            if _allowed(fname, ln, pos, lit, ALLOW):
                continue
            if in_math and _allowed(fname, ln, pos, lit, MATH_ALLOW):
                continue
            where = " (display math)" if in_display else " (math)" if in_math else ""
            out.append(Problem(fname, ln_no, "literal-number", f"'{lit}'{where}: bind it to a \\n macro | {ctx}"))
        out += glued
    return out


def literal_region(name: str, text: str) -> str:
    """The part of a file of :data:`LITERAL_GLOBS` that is scanned for literal numbers, with the rest blanked
    (line numbers kept): ``main.tex`` after its abstract (or its title page), a file with a preamble from
    ``\\begin{document}``, any other file whole."""
    stripped = strip_comments(text)
    if Path(name).name == MAIN_TEX:
        m = re.search(r"\\end\{abstract\}", stripped)
        start = m.end() if m else len(front_matter(text)[0])
    else:
        m = re.search(r"\\begin\{document\}", stripped)
        start = m.end() if m else 0
    return _mask(stripped, 0, start)


def scan_placeholders(fname: str, text: str, line_offset: int = 0) -> list[Problem]:
    out = []
    for ln_no, ln in enumerate(mask_definitions(strip_comments(text)).split("\n"), start=1 + line_offset):
        for m in PLACEHOLDER_RE.finditer(ln):
            out.append(Problem(fname, ln_no, "placeholder", f"'{m.group(0)}' | {ln.strip()[:100]}"))
    return out


# ============================================================================= words
_SENT_END = re.compile(r"(?<!\be\.g)(?<!\bi\.e)(?<!\bal)(?<!\bcf)(?<!\bvs)(?<!\bFig)(?<!\bEq)(?<!\bSect)[.!?](?=\s)"
                       r"|\n[ \t]*\n")


def _sentence(text: str, pos: int) -> str:
    start = 0
    for m in _SENT_END.finditer(text, 0, pos):
        start = m.end()
    m = _SENT_END.search(text, pos)
    return text[start:m.end() if m else len(text)]


def _word_allowed(fname: str, key: str, line: str, a: int, b: int, allow_words=()) -> bool:
    if key in allow_words:
        return True
    for rx, _ in PHRASE_ALLOW.get(key, []):
        if any(m.start() <= a and b <= m.end() for m in re.finditer(rx, line, re.I)):
            return True
    for glob, k, rx, _ in WORD_ALLOW:
        if k == key and fnmatch.fnmatch(fname, glob):
            if any(m.start() <= a and b <= m.end() for m in re.finditer(rx, line, re.I)):
                return True
    return False


def scan_words(fname: str, text: str, line_offset: int = 0, allow_words=()) -> list[Problem]:
    """Forbidden words in one text (comments, labels, citation keys, urls and paths excluded)."""
    stripped = strip_comments(text)
    raw_lines = stripped.split("\n")
    clean = mask_args(stripped)
    lines = clean.split("\n")
    starts, k = [], 0
    for ln in lines:
        starts.append(k)
        k += len(ln) + 1
    out = []
    for i, ln in enumerate(lines):
        for w in FORBIDDEN:
            for m in re.finditer(w.pattern, ln, re.I):
                if _word_allowed(fname, w.key, ln, m.start(), m.end(), allow_words):
                    continue
                if w.intro_context and Path(fname).name == INTRO_TEX:
                    if re.search(r"\\[Cc]ite[a-z]*\b", _sentence(stripped, starts[i] + m.start())):
                        continue
                out.append(Problem(fname, i + 1 + line_offset, "forbidden-word",
                                   f"'{m.group(0)}' ({w.reason}) | {raw_lines[i].strip()[:100]}"))
    return out


# ============================================================================= numbers.tex


@dataclass(frozen=True)
class MacroDef:
    name: str
    value: str
    line: int
    helper: bool = False
    allow_words: tuple = ()


_NEWCMD = re.compile(r"^\\newcommand\{\\([nw][A-Z][A-Za-z]*)\}\{(.*)\}\s*$")


def parse_numbers(text: str) -> dict[str, MacroDef]:
    """Macro definitions of a ``numbers.tex`` text; flags from the provenance comment line just above."""
    lines = text.split("\n")
    out = {}
    for i, ln in enumerate(lines):
        m = _NEWCMD.match(ln)
        if not m:
            continue
        prev = lines[i - 1] if i else ""
        allow = re.search(r"\[allow: ([^\]]*)\]", prev)
        out[m.group(1)] = MacroDef(m.group(1), m.group(2), i + 1, "[helper]" in prev,
                                   tuple(w.strip() for w in allow.group(1).split(",")) if allow else ())
    return out


def macro_uses(fname: str, text: str) -> list[tuple[str, int]]:
    """(macro, line) of every ``\\nName``/``\\wName`` use in a text (comments excluded)."""
    out = []
    for i, ln in enumerate(strip_comments(text).split("\n"), start=1):
        for m in MACRO_RE.finditer(ln):
            if m.group(1) not in LATEX_CLASH:
                out.append((m.group(1), i))
    return out


def expand_macros(text: str, defs: dict[str, MacroDef], depth: int = 5) -> str:
    """Replace ``\\nName{}`` / ``\\nName`` by the macro value (repeatedly, for nested macros)."""
    for _ in range(depth):
        new = re.sub(r"\\([nw][A-Z][A-Za-z]*)(?:\{\})?",
                     lambda m: defs[m.group(1)].value if m.group(1) in defs else m.group(0), text)
        if new == text:
            break
        text = new
    return text


# ============================================================================= abstract, keywords, plain text
_COMBINING = {'"': "\u0308", "'": "\u0301", "`": "\u0300", "^": "\u0302", "~": "\u0303", "=": "\u0304",
              ".": "\u0307"}


def latex_to_plain(s: str) -> str:
    """Plain text of a short LaTeX string (accents to Unicode, commands dropped, arguments kept)."""
    s = re.sub(r"\{\\ss\}|\\ss\b", "ß", s)
    s = re.sub(r'\\(["\'`^~=.])\s*\{?\s*([A-Za-z])\s*\}?',
               lambda m: unicodedata.normalize("NFC", m.group(2) + _COMBINING[m.group(1)]), s)
    s = s.replace("\\\\", " ").replace("~", " ").replace("\\,", " ").replace("\\ ", " ")
    s = s.replace("---", "\u2014").replace("--", "\u2013").replace("``", '"').replace("''", '"')
    s = re.sub(r"\\[&%$#_]", lambda m: m.group(0)[1], s)
    s = re.sub(r"\\[A-Za-z]+\*?", "", s)
    s = s.replace("{", "").replace("}", "")
    return unicodedata.normalize("NFC", re.sub(r"\s+", " ", s).strip())


def latex_words(text: str) -> list[str]:
    """Words of a LaTeX text as a reader counts them: an inline-math span or a citation is one word."""
    t = strip_comments(text)
    t = re.sub(r"\$[^$]*\$|\\\(.*?\\\)", " M ", t)
    t = re.sub(r"\\[Cc]ite[a-z]*\*?(?:\[[^\]]*\]){0,2}\{[^}]*\}", " C ", t)
    t = t.replace("{,}", ",").replace("~", " ")
    t = re.sub(r"\\[A-Za-z]+\*?", " ", t)
    t = t.replace("{", "").replace("}", "")
    return [w for w in t.split() if re.search(r"[A-Za-z0-9]", w)]


_KW_LINE = re.compile(r"^\s*(?:\\noindent\s*)?(?:\\(?:textbf|emph|textit|textsc)\s*\{)?\s*Key[\s~-]?words?\s*:?\s*\}?"
                      r"\s*:?\s*(.+?)\s*$", re.I)


def keywords(text: str) -> tuple[list[str], int] | None:
    """(keywords, line) of the first keyword line or ``\\keywords{...}`` of a text, or None."""
    stripped = strip_comments(text)
    m = re.search(r"\\keywords\s*\{", stripped)
    if m:
        e = _brace_end(stripped, m.end() - 1) or len(stripped)
        body, line = stripped[m.end():e - 1], stripped[:m.start()].count("\n") + 1
    else:
        for i, ln in enumerate(stripped.split("\n"), start=1):
            mm = _KW_LINE.match(ln)
            if mm:
                body, line = mm.group(1), i
                break
        else:
            return None
    body = re.sub(r"\\\\\s*$|\\par\b|\.\s*$", "", body.strip())
    sep = ";" if ";" in body else (r"\and" if r"\and" in body else ",")
    return [k.strip() for k in body.split(sep) if k.strip()], line


# ============================================================================= equations
def _separator(line: str) -> bool:
    """A source line that separates a display from the text: blank, or holding only ``%`` (no paragraph break)."""
    return line.strip() in ("", "%")


def scan_equations(fname: str, text: str) -> list[Problem]:
    raw = text.split("\n")
    lines = strip_comments(text).split("\n")
    out = []
    begin = re.compile(r"\\begin\{(" + "|".join(re.escape(e) for e in DISPLAY_ENVS + ("subequations",)) + r")\}")
    sub_depth = 0
    for i, ln in enumerate(lines):
        for m in begin.finditer(ln):
            env = m.group(1)
            if env == "subequations":
                sub_depth += 1
            if env in NUMBERED_ENVS or env == "subequations":
                if env != "subequations" and sub_depth:
                    continue
                if ln[:m.start()].strip() or (i > 0 and not _separator(raw[i - 1])):
                    out.append(Problem(fname, i + 1, "equation", f"no blank or '%' line before \\begin{{{env}}}"))
                endpat = re.compile(r"\\end\{" + re.escape(env) + r"\}")
                for j in range(i, len(lines)):
                    me = endpat.search(lines[j], m.end() if j == i else 0)
                    if me:
                        body = "\n".join(lines[i:j + 1])
                        if env in ("align", "gather", "flalign", "alignat"):
                            rows = [r for r in re.split(r"\\\\(?!\[)|\\\\\[[^\]]*\]", body) if r.strip()]
                            nonum = len(re.findall(r"\\(?:nonumber|notag)\b", body))
                            if rows and nonum >= len(rows):
                                out.append(Problem(fname, i + 1, "equation", f"every line of {env} is \\nonumber"))
                        if lines[j][me.end():].strip() or (j + 1 < len(lines) and not _separator(raw[j + 1])):
                            out.append(Problem(fname, j + 1, "equation",
                                               f"no blank or '%' line after \\end{{{env}}}"))
                        break
                else:
                    out.append(Problem(fname, i + 1, "equation", f"\\begin{{{env}}} without \\end"))
            else:
                hint = " (use align)" if env.startswith("eqnarray") else ""
                out.append(Problem(fname, i + 1, "equation", f"unnumbered or deprecated display {env}{hint}: "
                                                             "every display equation is numbered"))
        if re.search(r"\\end\{subequations\}", ln):
            sub_depth = max(0, sub_depth - 1)
        if "$$" in ln:
            out.append(Problem(fname, i + 1, "equation", "$$ display: use a numbered equation"))
        if re.search(r"(?<!\\)\\\[", ln):
            out.append(Problem(fname, i + 1, "equation", "\\[ display: use a numbered equation"))
    return out


# ============================================================================= floats


@dataclass(frozen=True)
class SrcLine:
    file: str
    line: int
    text: str


_INPUT = re.compile(r"\\(input|include|InputIfFileExists)\s*\{([^}]*)\}")


def expand_inputs(paper: Path, fname: str, depth: int = 0) -> tuple[list[SrcLine], list[Problem]]:
    """Comment-stripped lines of ``fname`` with ``\\input``/``\\include`` files spliced in (file, line kept)."""
    lines = strip_comments((paper / fname).read_text()).split("\n")
    out, probs = [], []
    for i, ln in enumerate(lines, start=1):
        pos = 0
        for m in _INPUT.finditer(ln):
            out.append(SrcLine(fname, i, ln[pos:m.start()]))
            name = m.group(2).strip()
            name = name if name.endswith(".tex") else name + ".tex"
            if Path(name).name in DEFINITION_FILES:
                pass
            elif (paper / name).exists() and depth < 10:
                sub, pr = expand_inputs(paper, name, depth + 1)
                out += sub
                probs += pr
            elif m.group(1) != "InputIfFileExists":
                probs.append(Problem(fname, i, "missing-file", f"\\{m.group(1)}{{{m.group(2)}}}: file not found"))
            pos = m.end()
        out.append(SrcLine(fname, i, ln[pos:]))
    return out, probs


_FLOAT_BEGIN = re.compile(r"\\begin\{(figure\*?|table\*?|sidewaysfigure|sidewaystable)\}")
_FLOAT_END = re.compile(r"\\end\{(figure\*?|table\*?|sidewaysfigure|sidewaystable)\}")
_REF = re.compile(r"\\(?:ref|cref|Cref|autoref|vref|Vref|pageref|labelcref|cpageref|Cpageref)\*?\{([^}]*)\}"
                  r"|\\(?:crefrange|Crefrange)\*?\{([^}]*)\}\{([^}]*)\}|\\hyperref\[([^\]]*)\]")


def scan_float_order(lines: list[SrcLine]) -> list[Problem]:
    """Figures and tables must be first cited in numerical order, and every one must be cited."""
    floats = {"figure": [], "table": []}         # per kind: [(first label, file, line)]
    label_of: dict[str, tuple[str, int]] = {}    # label -> (kind, index)
    cites: list[tuple[str, str, int]] = []       # (label, file, line) in text order, outside floats
    cur = None                                   # (kind, index) of the float being read
    for sl in lines:
        t = sl.text
        for tok in re.finditer(r"\\begin\{[^}]*\}|\\end\{[^}]*\}|\\label\{[^}]*\}|\\ContinuedFloat\b|" + _REF.pattern,
                               t):
            s = tok.group(0)
            mb, me = _FLOAT_BEGIN.match(s), _FLOAT_END.match(s)
            if mb:
                kind = "figure" if "figure" in mb.group(1) else "table"
                floats[kind].append([None, sl.file, sl.line])
                cur = (kind, len(floats[kind]) - 1)
            elif me:
                cur = None
            elif s.startswith("\\ContinuedFloat") and cur is not None:
                kind, idx = cur
                if idx > 0:
                    floats[kind].pop()
                    cur = (kind, idx - 1)
            elif s.startswith("\\label{") and cur is not None:
                lab = s[len("\\label{"):-1].strip()
                label_of[lab] = cur
                if floats[cur[0]][cur[1]][0] is None:
                    floats[cur[0]][cur[1]][0] = lab
            elif cur is None and not s.startswith(("\\begin", "\\end", "\\label", "\\ContinuedFloat")):
                m = _REF.match(s)
                labs = ",".join(g for g in m.groups() if g)
                for lab in (x.strip() for x in labs.split(",")):
                    cites.append((lab, sl.file, sl.line))
    out = []
    cited = {"figure": set(), "table": set()}
    for lab, f, ln in cites:
        if lab not in label_of:
            continue
        kind, idx = label_of[lab]
        if idx in cited[kind]:
            continue
        missing = [j for j in range(idx) if j not in cited[kind]]
        if missing:
            j = missing[0]
            out.append(Problem(f, ln, "float-order", f"{kind.capitalize()} {idx + 1} ({lab}) is first cited before "
                                                     f"{kind.capitalize()} {j + 1} ({floats[kind][j][0]})"))
        cited[kind].add(idx)
    for kind, lst in floats.items():
        for idx, (lab, f, ln) in enumerate(lst):
            if idx not in cited[kind]:
                out.append(Problem(f, ln, "float-order", f"{kind.capitalize()} {idx + 1} ({lab}) is never cited"))
    return out


# ============================================================================= title page
_AST = re.compile(r"\\textsuperscript\s*\{\s*(?:\*|\\ast|\\textasteriskcentered)\s*\}|\^\s*\{?\s*(?:\*|\\ast)\s*\}?")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_RH_CMD = re.compile(r"\\(?:runninghead|runningtitle|shorttitle|titlerunning)\s*\{")
_RH_LINE = re.compile(r"^\s*(?:\\noindent\s*)?(?:\\(?:textbf|emph|textit|textsc)\s*\{)?\s*"
                      r"(?:running[\s~]+(?:head|title)"
                      r"|short[\s~]+title)\s*:?\s*\}?\s*:?\s*(.+?)\s*$", re.I)
_UNI = re.compile(r"University[\s~]+of[\s~]+T(?:\u00fc|ue)bingen")


def front_matter(text: str) -> tuple[str, int]:
    """Comment-stripped title-page part of ``main.tex`` (up to the abstract or the first section)."""
    t = strip_comments(text)
    ends = [m.start() for m in (re.search(p, t) for p in (r"\\begin\{abstract\}", r"\\input\{sec_",
                                                          r"\\section\*?\{")) if m]
    end = min(ends) if ends else len(t)
    return t[:end], t[:end].count("\n") + 1


def scan_title_page(fname: str, text: str) -> list[Problem]:
    fm, last = front_matter(text)
    out = []
    # running head
    rh, rh_line = None, last
    m = _RH_CMD.search(fm)
    if m:
        e = _brace_end(fm, m.end() - 1) or len(fm)
        rh, rh_line = fm[m.end():e - 1], fm[:m.start()].count("\n") + 1
    else:
        for i, ln in enumerate(fm.split("\n"), start=1):
            mm = _RH_LINE.match(ln)
            if mm:
                rh, rh_line = re.sub(r"\\\\\s*(\[[^\]]*\])?$|\\par\b", "", mm.group(1)).strip(), i
                break
    if rh is None:
        out.append(Problem(fname, last, "running-head", "no running head ('\\noindent\\textbf{Running head:} ...')"))
    else:
        plain = latex_to_plain(rh)
        if not plain:
            out.append(Problem(fname, rh_line, "running-head", "empty running head"))
        elif len(plain) > RUNNING_HEAD_MAX:
            out.append(Problem(fname, rh_line, "running-head", f"{len(plain)} characters including spaces "
                                                               f"(limit {RUNNING_HEAD_MAX}): {plain!r}"))
    # corresponding author: the asterisk marks the author's name (inside \author{...} when there is one)
    ma = re.search(r"\\author\s*\{", fm)
    who = fm[ma.end():(_brace_end(fm, ma.end() - 1) or len(fm)) - 1] if ma else fm
    if not _AST.search(who):
        where = " in \\author{...}" if ma else ""
        out.append(Problem(fname, last, "corresponding", f"no asterisk marking the corresponding author{where}"))
    if not re.search(r"corresponding[\s~]+author", fm, re.I):
        out.append(Problem(fname, last, "corresponding", "no 'Corresponding author' statement on the title page"))
    if not _EMAIL.search(fm.replace("\\_", "_")):
        out.append(Problem(fname, last, "corresponding", "no e-mail address on the title page"))
    # affiliation
    plain_fm = latex_to_plain(fm)
    if not _UNI.search(plain_fm):
        out.append(Problem(fname, last, "affiliation", "affiliation does not name the University of T\u00fcbingen"))
    if not re.search(r"\bGermany\b", plain_fm):
        out.append(Problem(fname, last, "affiliation", "affiliation does not name the country (Germany)"))
    return out


# ============================================================================= whole paper
def _excluded(name: str) -> bool:
    return any(fnmatch.fnmatch(name, g) for g in SCAN_EXCLUDE)


def manuscript_files(paper: Path) -> list[Path]:
    """Every .tex file of the paper (top level, tables/, figures/) except definitions, bibliography, letters."""
    files = [p for p in sorted(paper.glob("*.tex")) if not _excluded(p.name)]
    for sub in ("tables", "figures"):
        files += sorted((paper / sub).glob("*.tex")) if (paper / sub).is_dir() else []
    return files


def manuscript_started(paper: Path) -> bool:
    return (paper / MAIN_TEX).exists() or any(paper.glob(PROSE_GLOB))


def _rel(paper: Path, p: Path) -> str:
    return str(p.relative_to(paper))


def abstract_source(paper: Path) -> tuple[str, str, int] | None:
    """(file, text, line offset) of the abstract: ``sec_abstract.tex``, else the abstract of ``main.tex``."""
    if (paper / ABSTRACT_TEX).exists():
        return ABSTRACT_TEX, (paper / ABSTRACT_TEX).read_text(), 0
    if (paper / MAIN_TEX).exists():
        t = (paper / MAIN_TEX).read_text()
        m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", t, re.S)
        if m:
            return MAIN_TEX, m.group(1), t[:m.start(1)].count("\n")
    return None


def abstract_word_count(paper: Path | None = None, numbers_text: str | None = None) -> int | None:
    """Words of the abstract after macro expansion, as ``check_paper`` counts them (None if there is no abstract)."""
    P = Path(paper) if paper is not None else Path(S.PAPER)
    if numbers_text is None:
        numbers_text = (P / "numbers.tex").read_text() if (P / "numbers.tex").exists() else ""
    ab = abstract_source(P)
    if ab is None:
        return None
    return len(latex_words(expand_macros(strip_comments(ab[1]), parse_numbers(numbers_text))))


def check_paper(paper: Path | None = None, numbers_text: str | None = None) -> list[Problem]:
    """Every rule of this module on the paper directory (default ``paper/sagmb``).

    ``numbers_text`` is the ``numbers.tex`` text to check against (default: the file in the paper
    directory); ``prose_numbers`` passes the freshly rendered text."""
    P = Path(paper) if paper is not None else Path(S.PAPER)
    if numbers_text is None:
        numbers_text = (P / "numbers.tex").read_text() if (P / "numbers.tex").exists() else ""
    defs = parse_numbers(numbers_text)
    started = manuscript_started(P)
    out: list[Problem] = []

    # wording macros: forbidden words in their values
    for d in defs.values():
        if d.name.startswith("w"):
            for p in scan_words("numbers.tex", d.value, d.line - 1, allow_words=d.allow_words):
                out.append(p)
    if not started:
        return sorted(set(out))
    if not (P / MAIN_TEX).exists():
        out.append(Problem(MAIN_TEX, 0, "missing-file", "the manuscript has prose files but no main.tex"))

    # prose, supplement, declarations and appendices: literal numbers
    for p in sorted({q for g in LITERAL_GLOBS for q in P.glob(g)}):
        out += scan_literals(p.name, literal_region(p.name, p.read_text()))
    ab = abstract_source(P)
    if ab is None:
        out.append(Problem(MAIN_TEX, 0, "abstract",
                           f"no abstract ({ABSTRACT_TEX} or \\begin{{abstract}} in {MAIN_TEX})"))
    else:
        f, txt, off = ab
        if f == MAIN_TEX:
            out += scan_literals(f, txt, off)
        n = len(latex_words(expand_macros(strip_comments(txt), defs)))
        if n > ABSTRACT_MAX_WORDS:
            out.append(Problem(f, off + 1, "abstract", f"{n} words after macro expansion (limit {ABSTRACT_MAX_WORDS})"))
    # keywords: title page of main.tex, else the abstract file
    kw = None
    for f in (MAIN_TEX, ABSTRACT_TEX):
        if (P / f).exists() and (kw := keywords((P / f).read_text())) is not None:
            kw = (f, *kw)
            break
    if kw is None:
        out.append(Problem(MAIN_TEX, 0, "keywords", "no keywords ('\\noindent\\textbf{Keywords:} a; b; c')"))
    elif not KEYWORDS_RANGE[0] <= len(kw[1]) <= KEYWORDS_RANGE[1]:
        out.append(Problem(kw[0], kw[2], "keywords", f"{len(kw[1])} keywords ({KEYWORDS_RANGE[0]}-"
                                                     f"{KEYWORDS_RANGE[1]} required)"))

    # every manuscript file: words, footnotes, equations, macro uses
    uses: dict[str, list[str]] = {}
    for p in manuscript_files(P):
        rel, txt = _rel(P, p), p.read_text()
        out += scan_words(rel, txt) + scan_placeholders(rel, txt)
        for i, ln in enumerate(strip_comments(txt).split("\n"), start=1):
            for m in FOOTNOTE_RE.finditer(ln):
                out.append(Problem(rel, i, "footnote", f"{m.group(0)}: SAGMB asks to avoid footnotes (use "
                                                       "parentheses; table notes via textable)"))
        if p.parent == P:
            out += scan_equations(rel, txt)
        for name, line in macro_uses(rel, txt):
            uses.setdefault(name, []).append(f"{rel}:{line}")
            if name not in defs:
                out.append(Problem(rel, line, "macro-undefined", f"\\{name} is not defined in numbers.tex"))
    for d in defs.values():
        if not d.helper and d.name not in uses:
            out.append(Problem("numbers.tex", d.line, "macro-unused", f"\\{d.name} is defined but not used "
                                                                      "(use it, remove it, or mark it helper)"))

    # floats and title page
    for doc in (MAIN_TEX, SUPPLEMENT_TEX):
        if (P / doc).exists():
            lines, pr = expand_inputs(P, doc)
            out += pr + scan_float_order(lines)
    if (P / MAIN_TEX).exists():
        out += scan_title_page(MAIN_TEX, (P / MAIN_TEX).read_text())

    # references: placeholders in the curated list, uncited and undefined entries, stale generated lists
    from . import bibliography
    out += bibliography.problems(P)
    return sorted(set(out))


def macro_use_sites(paper: Path | None = None) -> dict[str, list[str]]:
    """``{macro: ["file:line", ...]}`` over every manuscript file (for the binding audit)."""
    P = Path(paper) if paper is not None else Path(S.PAPER)
    uses: dict[str, list[str]] = {}
    for p in manuscript_files(P):
        for name, line in macro_uses(_rel(P, p), p.read_text()):
            uses.setdefault(name, []).append(f"{_rel(P, p)}:{line}")
    return uses


def report(problems: list[Problem], header: str = "[check]", limit: int = 400) -> None:
    if not problems:
        print(f"{header} no problems")
        return
    kinds = {}
    for p in problems:
        kinds[p.kind] = kinds.get(p.kind, 0) + 1
    print(f"{header} {len(problems)} problems (" + ", ".join(f"{k} {n}" for k, n in sorted(kinds.items())) + "):")
    for p in problems[:limit]:
        print("   ", p)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sagmb.paper_assets.checker", description=__doc__.split("\n")[0])
    ap.add_argument("--paper", type=Path, default=None, help="paper directory (default paper/sagmb)")
    a = ap.parse_args(argv)
    probs = check_paper(a.paper)
    report(probs)
    return 1 if probs else 0


if __name__ == "__main__":
    # run the imported module, not this __main__ copy: bibliography.py builds its Problems from the former
    from sagmb.paper_assets import checker as _checker
    sys.exit(_checker.main())
