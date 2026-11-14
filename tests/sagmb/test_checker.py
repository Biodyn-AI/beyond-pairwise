"""Tests of the manuscript checker (sagmb.paper_assets.checker).

* a complete minimal manuscript passes (positive control), and each mutation of it produces exactly the
  problem kind of the rule it breaks, with ``file:line``;
* the literal-number scanner flags numbers in text, inline math and display math (also leading-dot decimals)
  and ignores references, citations, years in a date or author-year citation context, interval levels,
  equation constants 0-3 and MATH_ALLOW entries, macro definitions, lengths and allow-listed identifiers; it
  covers sec_*.tex, the supplement body and main.tex after the abstract (declarations, appendices);
* forbidden words (causal verbs, scGPT*, review history), their phrase allow-list, the declaration phrases of
  main.tex, the Introduction-context rule and the ``allow_words`` of wording macros;
* abstract length after macro expansion, keywords, footnotes, equation numbering and separator lines (blank or
  '%'), float citation order (with ``\\ContinuedFloat``), running head, corresponding author and affiliation;
* the reference rules (placeholders in references.tex, uncited entries, undefined citation keys) on the
  minimal manuscript (bibliography.py has its own tests);
* the committed manuscript in ``paper/sagmb`` is checked without crashing.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_checker.py``
"""
from __future__ import annotations

from pathlib import Path

import pytest

from sagmb import common
from sagmb.paper_assets import checker as K

NUMBERS = "\n".join([
    "% PRESPECIFIED:shared.block_min_cells",
    r"\newcommand{\nBlockMinCells}{50}",
    "% PRESPECIFIED:shared.alpha [helper]",
    r"\newcommand{\nAlpha}{0.05}",
    "%   case: ... -> equivalent",
    "% wording: otherwise [allow: orthogonal]",
    r"\newcommand{\wTostOutcome}{orthogonal within the margin}",
    "",
])

MAIN = r"""\documentclass[11pt,a4paper]{article}
\usepackage{amsmath}
\providecommand{\TODO}[1]{\textcolor{red}{[TODO: #1]}}
\InputIfFileExists{numbers.tex}{}{}
\title{Null models and dependence}
\author{Ihor Kendiukhov\textsuperscript{*}\\
  Department of Computer Science, University of T\"ubingen, Sand 14, 72076 T\"ubingen, Germany\\
  \texttt{kenduhov.ig@gmail.com}}
\begin{document}
\maketitle
\noindent\textsuperscript{*}Corresponding author: Ihor Kendiukhov (kenduhov.ig@gmail.com).\\
\noindent\textbf{Running head:} Null models for single-cell co-expression networks

\begin{abstract}
\input{sec_abstract}
\end{abstract}

\noindent\textbf{Keywords:} single-cell RNA sequencing; null models; network motifs

\input{sec_intro}
\input{sec_methods}
\input{references}
\end{document}
"""

ABSTRACT = r"""We study blocks of at least \nBlockMinCells{} cells, and the outcome is \wTostOutcome{}.
"""

INTRO = r"""\section{Introduction}\label{sec:intro}
Co-expression is not causal evidence \citep{pearl2009}.
Gene regulatory networks are benchmarked against curated regulatory references, as in Fosdick et al.\ (2018).
Figure~\ref{fig:a} shows the design and Table~\ref{tab:a} the data.
"""

METHODS = r"""\section{Methods}\label{sec:methods}
The statistic is

\begin{equation}
  z = \operatorname{atanh}(r) \sqrt{n - 3},
  \label{eq:z}
\end{equation}

with $n - 3 > 0$, and we report 95\% confidence intervals (\Cref{fig:b}).

\begin{figure}[tbp]
\caption{Design.}\label{fig:a}
\end{figure}
\begin{figure}[tbp]
\caption{Results; compare Figure~\ref{fig:a}.}\label{fig:b}
\end{figure}
\begin{table}[tbp]
\caption{Data.}\label{tab:a}
\end{table}
"""

REFS = r"""% Curated reference list (master).
\providecommand{\doi}[1]{doi:#1}

\begin{thebibliography}{9}

% Crossref record checked.
\bibitem[Pearl(2009)]{pearl2009}
Pearl, J. (2009).
\newblock Causality.

\end{thebibliography}
"""

SUPP = r"""\documentclass[11pt,a4paper]{article}
\setlength{\parskip}{2pt}
\begin{document}
\section{Sensitivity analyses}\label{sec:S-sens}
The core sensitivities of each component are listed here.
\end{document}
"""

FILES = {"main.tex": MAIN, "sec_abstract.tex": ABSTRACT, "sec_intro.tex": INTRO, "sec_methods.tex": METHODS,
         "numbers.tex": NUMBERS, "references.tex": REFS}


def write_paper(root: Path, **override) -> Path:
    files = dict(FILES)
    files.update(override)
    root.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        if text is not None:
            (root / name).write_text(text)
    return root


def kinds(problems) -> list[str]:
    return sorted({p.kind for p in problems})


# ----------------------------------------------------------------------------- whole manuscript
def test_minimal_manuscript_passes(tmp_path):
    probs = K.check_paper(write_paper(tmp_path / "p"))
    assert probs == [], [str(p) for p in probs]


def test_empty_paper_dir_checks_only_macros(tmp_path):
    p = tmp_path / "p"
    p.mkdir()
    assert K.check_paper(p) == []
    (p / "numbers.tex").write_text("% x\n\\newcommand{\\wBad}{a causal effect}\n")
    assert kinds(K.check_paper(p)) == ["forbidden-word"]


def test_prose_without_main_is_reported(tmp_path):
    p = write_paper(tmp_path / "p", **{"main.tex": None})
    assert "missing-file" in kinds(K.check_paper(p))


@pytest.mark.parametrize("file,old,new,kind", [
    ("sec_methods.tex", "with $n - 3 > 0$", "with $n - 3 > 0$ and 17 blocks", "literal-number"),
    ("sec_methods.tex", r"(\Cref{fig:b})", r"(\Cref{fig:b}; Figure 2)", "literal-ref"),
    ("sec_intro.tex", "are benchmarked", "are causally benchmarked", "forbidden-word"),
    ("sec_methods.tex", "we report", r"we report\footnote{x}", "footnote"),
    ("sec_methods.tex", "{equation}", "{equation*}", "equation"),
    ("sec_methods.tex", "The statistic is\n\n", "The statistic is\n", "equation"),
    ("sec_methods.tex", "\\end{equation}\n\nwith", "\\end{equation}\nwith", "equation"),
    ("sec_intro.tex", r"Figure~\ref{fig:a} shows", r"Figure~\ref{fig:b} shows", "float-order"),
    ("main.tex", "Null models for single-cell co-expression networks",
     "Null models for single-cell co-expression networks, their dependence structure and calibration", "running-head"),
    ("main.tex", r"Ihor Kendiukhov\textsuperscript{*}", "Ihor Kendiukhov", "corresponding"),
    ("main.tex", r"\noindent\textsuperscript{*}Corresponding author: Ihor Kendiukhov (kenduhov.ig@gmail.com).\\",
     "", "corresponding"),
    ("main.tex", r"University of T\"ubingen, Sand", "University of Tubingen, Sand", "affiliation"),
    ("main.tex", "72076 T\\\"ubingen, Germany", "72076 T\\\"ubingen", "affiliation"),
    ("main.tex", "; network motifs", "", "keywords"),
    ("sec_abstract.tex", "We study", r"We study \nUndefinedMacro{} and", "macro-undefined"),
    ("sec_abstract.tex", "We study", r"We study \TODO{fill} and", "placeholder"),
    ("numbers.tex", "% PRESPECIFIED:shared.alpha [helper]", "% PRESPECIFIED:shared.alpha", "macro-unused"),
    # literal numbers in display math, in leading-dot decimals, as false years, in the appendix of main.tex
    ("sec_methods.tex", r"\sqrt{n - 3},", r"\sqrt{n - 3} + 0.37,", "literal-number"),
    ("sec_methods.tex", "with $n - 3 > 0$", "with $n - 3 > 0$ and $p < .05$", "literal-number"),
    ("sec_intro.tex", "Fosdick et al.\\ (2018)", "Kidney 2048 cells", "literal-number"),
    ("main.tex", "\\input{references}", "\\appendix\n\\section{Proofs}\nWith 592317 cells.\n\\input{references}",
     "literal-number"),
    # equations: a '%' line separates, a comment with text does not
    ("sec_methods.tex", "The statistic is\n\n", "The statistic is\n% the statistic\n", "equation"),
    # references: placeholder in the master list, uncited entry, undefined citation key
    ("references.tex", "\\newblock Causality.", "\\newblock Causality. \\TODO{pages}", "placeholder"),
    ("references.tex", "\\end{thebibliography}", "\\bibitem[Nobody(2020)]{nobody2020}\nNobody (2020).\n\n"
     "\\end{thebibliography}", "uncited-reference"),
    ("sec_intro.tex", "\\citep{pearl2009}", "\\citep{pearl2009,nobody2020}", "citation-undefined"),
    # forbidden words of the review history
    ("sec_intro.tex", "Figure~\\ref{fig:a} shows", "As revised, Figure~\\ref{fig:a} shows", "forbidden-word"),
])
def test_each_rule_fires(tmp_path, file, old, new, kind):
    texts = dict(FILES)
    assert texts[file].count(old) >= 1, old
    p = write_paper(tmp_path / "p", **{file: texts[file].replace(old, new)})
    probs = K.check_paper(p)
    assert kinds(probs) == [kind], [str(x) for x in probs]
    assert all(str(x).startswith(f"{x.file}:{x.line}: [{x.kind}]") for x in probs)


def test_problem_lines_point_at_the_source(tmp_path):
    p = write_paper(tmp_path / "p", **{"sec_methods.tex": METHODS.replace("we report", "we report 12 tests and")})
    (prob,) = K.check_paper(p)
    assert (prob.file, prob.kind) == ("sec_methods.tex", "literal-number")
    assert "12 tests" in (p / "sec_methods.tex").read_text().split("\n")[prob.line - 1]


def test_abstract_word_limit_counts_expanded_macros(tmp_path):
    words = " ".join(["word"] * 195)
    p = write_paper(tmp_path / "p", **{"sec_abstract.tex": words + r" \nBlockMinCells{} \wTostOutcome{}." + "\n"})
    assert K.check_paper(p) == []                              # 195 + 1 + 4 words
    longer = words + r" \nBlockMinCells{} \wTostOutcome{} and more." + "\n"
    p = write_paper(tmp_path / "q", **{"sec_abstract.tex": longer})
    (prob,) = K.check_paper(p)
    assert prob.kind == "abstract" and "202 words" in prob.message


def test_percent_lines_separate_equations(tmp_path):
    methods = METHODS.replace("The statistic is\n\n", "The statistic is\n%\n").replace(
        "\\end{equation}\n\nwith", "\\end{equation}\n%\nwith")
    assert methods != METHODS
    assert K.check_paper(write_paper(tmp_path / "p", **{"sec_methods.tex": methods})) == []


def test_supplement_body_is_bound(tmp_path):
    p = write_paper(tmp_path / "p", **{"supplement.tex": SUPP})
    assert K.check_paper(p) == []                              # 11pt and 2pt of the preamble are not prose
    p = write_paper(tmp_path / "q", **{"supplement.tex": SUPP.replace("are listed here", "change 17 labels")})
    (prob,) = K.check_paper(p)
    assert (prob.file, prob.line, prob.kind) == ("supplement.tex", 5, "literal-number") and "'17'" in prob.message
    p = write_paper(tmp_path / "r", **{"supp_lung.tex": "The lung has 4 donors.\n"})
    assert [(x.file, x.kind) for x in K.check_paper(p)] == [("supp_lung.tex", "literal-number")]


def test_main_declarations_and_appendix_are_bound(tmp_path):
    decl = ("\\section*{Use of Large Language Models, AI and Machine Learning Tools}\n"
            "Claude Code was used with the model Claude Opus 5.5 from 2026-10-26; agents critiqued that plan as a "
            "statistical referee, audited an earlier version of the manuscript and searched for potential referees.\n"
            "\\section*{Data availability}\nTRRUST version~2 \\citep{pearl2009}, checksums SHA-256, unchanged since "
            "2018.\n\\appendix\n\\section{Symbols}\\label{app:symbols}\n")
    main = MAIN.replace("\\input{references}", decl + "\\input{references}")
    assert K.check_paper(write_paper(tmp_path / "p", **{"main.tex": main})) == []
    bad = main.replace("\\section{Symbols}", "\\section{Symbols}\nThere are 12 symbols, as the referee asked.")
    probs = K.check_paper(write_paper(tmp_path / "q", **{"main.tex": bad}))
    assert sorted((x.kind, x.message.split("'")[1]) for x in probs) == [("forbidden-word", "referee"),
                                                                       ("literal-number", "12")]
    # the title page (address, ORCID) is not scanned
    assert "72076" in MAIN and K.literal_region("main.tex", MAIN).count("72076") == 0


def test_inline_abstract_in_main(tmp_path):
    main = MAIN.replace(r"\input{sec_abstract}", r"We use 25 cells, \nBlockMinCells{} and \wTostOutcome{}.")
    p = write_paper(tmp_path / "p", **{"main.tex": main, "sec_abstract.tex": None})
    probs = K.check_paper(p)
    assert [(x.file, x.kind) for x in probs] == [("main.tex", "literal-number")]


# ----------------------------------------------------------------------------- literal numbers
def lits(text, fname="sec_results.tex"):
    return [p.message.split("'")[1] for p in K.scan_literals(fname, text) if p.kind == "literal-number"]


def test_literal_numbers_flagged_and_ignored():
    text = "\n".join([
        r"The rate was 0.071 [0.06, 0.08] and $p = 1.2\times10^{-3}$.",
        r"Bound \nAlpha{} (\Cref{tab:x}, \citet{bradley1978}, \citep[p.~12]{a}, \url{https://x.org/1}).",
        r"As in Fosdick et al.\ 2018 and Bradley (1978)~\citep{bradley1978}, with 95\% Monte Carlo intervals.",
        r"\begin{equation} a = 2 b_{1} \label{eq:x} \end{equation}",
        r"% a comment with 0.77",
        r"Components C1 and M2, nulls N1b, edge set E5a, scenario S3, gate G-A4, CR2 and 10x 3' v3 chemistry.",
        r"\newcommand{\foo}[2]{#1 + 7} and \hspace{2mm} and $x_{ij} \in \{0, 1\}$ and $2^{1-J}$.",
        r"Difference $-0.11$ at 12.6-fold; $J = 4$ donors; Q20 and x0.37; 95\% of edges.",
    ])
    assert lits(text) == ["0.071", "0.06", "0.08", "1.2", "10", "0.11", "12.6", "4", "95", "Q20", "x0.37"]


def test_years_only_in_date_or_citation_context():
    text = (r"We used 2000 cells; Of 2019 pairs; accessed 2026-10-26, in October 2026, Smith, 1996, and (1994a); "
            r"Overall 2000 edges, Kidney 2048 cells and the block cap (2000).")
    assert lits(text) == ["2000", "2019", "1996", "1994", "2000", "2048", "2000"]
    ok = (r"Fosdick et al.\ 2018, Fosdick et al.\ (2018), (Milo et al., 2002; Zalesky et al., 2012a), "
          r"Bradley (1978)~\citep{bradley1978}, Smith and Jones (2001) \citealp{sj2001}, Bradley 1978 \citep{b}.")
    assert lits(ok) == []
    near = r"In 2019 \citep{x}, Kidney 2048 cells \citep{x}, the cap (2000) \citep{x}."
    assert lits(near) == ["2019", "2048", "2000"]


def test_year_allow_entries(monkeypatch):
    monkeypatch.setattr(K, "YEAR_ALLOW", [("sec_d.tex", r"release of ((?:19|20)\d\d)", "release year")])
    assert lits("the release of 2018", "sec_d.tex") == []
    assert lits("the release of 2018", "sec_other.tex") == ["2018"]


def test_display_math_uses_the_inline_rule():
    eq = ("\\begin{equation}\n\\hat\\rho = 0.37, n = 592317, \\sum_{i=1}^{n} x_i^{2} \\le 3\n\\label{eq:a}\n"
          "\\end{equation}")
    assert lits(eq) == ["0.37", "592317"]
    msgs = [p.message for p in K.scan_literals("sec_x.tex", eq)]
    assert all("(display math)" in m for m in msgs)
    assert lits("\\[ x = 4.5 \\] and $$ y = 7 $$") == ["4.5", "7"]
    assert lits("\\begin{align}\n a &= 1.06/(n-3) \\\\\n b &= \\frac{1.06}{n - 3}\n\\end{align}") == []   # MATH_ALLOW
    assert lits("\\begin{alignat}{4}\n a &= b\n\\end{alignat}") == []          # the column count is an argument
    assert lits("\\begin{equation}\n z \\text{ for } C1, E5a \\text{ and } Q20\n\\end{equation}") == []


def test_leading_dot_decimals():
    text = r"with r = .37, $p < .05$ and 0.5; v2 and log1p stay identifiers, v2.1 is glued"
    assert lits(text) == [".37", ".05", "0.5", "v2.1"]


def test_lone_math_integer_is_a_count():
    assert lits(r"We found $3$ optima and $x_{1}$ and $\{0,1\}$.") == ["3"]


def test_licensed_sentence_identifiers():
    """The identifiers that shared.wording_rule adds for the licensed sentences pass; their near misses do not."""
    ok = r"Methods M10, M11, M12, M13 and M7c; the AT2 to AT1 lineage; the arm-A cells A1, A2, A3 and A4."
    assert lits(ok) == []
    near = r"Not M14, M7d, M10b, AT3, A0 or A5, while M2, N1b and C4 stay identifiers."
    assert lits(near) == ["M14", "M7d", "M10b", "AT3", "A0", "A5"]


def test_literal_refs():
    probs = K.scan_literals("sec_x.tex", r"See Figure 2, Table~S3 and Section~\ref{sec:a}; Appendix A.")
    assert [p.kind for p in probs] == ["literal-ref", "literal-ref"]


def test_allow_list_entries_are_used(monkeypatch):
    monkeypatch.setattr(K, "MATH_ALLOW", [("sec_m.tex", r"(1\.06)/\(n", "Fieller constant")])
    assert lits(r"Variance $1.06/(n-3)$.", "sec_m.tex") == []
    assert lits(r"Variance $1.06/(n-3)$.", "sec_other.tex") == ["1.06"]


# ----------------------------------------------------------------------------- words
def words(text, fname="sec_results.tex", allow=()):
    return [p.message.split("'")[1] for p in K.scan_words(fname, text, allow_words=allow)]


def test_review_history_and_causal_verbs():
    text = ("It drove and has driven the drive; scGPTs; revised, a revision, the referee, the previous version, an "
            "earlier submission, in response to the comments; a data-driven null.")
    assert words(text) == ["scGPTs", "drove", "driven", "drive", "revised", "revision", "referee",
                           "previous version", "earlier submission", "in response to"]


def test_declaration_phrases_are_allowed_in_main_only():
    decl = ("agents critiqued that plan as a statistical referee and audited an earlier version of the manuscript, "
            "and searched for potential referees; the literature and referee search; the author wrote or revised")
    assert words(decl, "main.tex") == []
    assert words(decl, "sec_intro.tex") == ["referee", "earlier version", "referees", "referee", "revised"]
    assert words("as the referee asked, we revised the text", "main.tex") == ["referee", "revised"]


def test_forbidden_words():
    text = ("scGPT and foundation models, in silico ablation, an intervention, causal drives, TF regulates target, "
            "orthogonal scores, variance explained, RNA velocity, as the reviewer asked.")
    assert words(text) == ["scGPT", "foundation models", "in silico", "ablation", "intervention", "causal",
                           "drives", "regulates", "orthogonal", "variance explained", "RNA velocity", "reviewer"]


def test_regulat_phrases_allowed():
    text = ("Gene regulatory networks, transcriptional regulators and regulatory references; TRRUST (Transcriptional "
            "Regulatory Relationships Unraveled by Sentence-based Text mining). \\cite{regulation2019}")
    assert words(text) == []
    assert words("regulatory effects of TFs") == ["regulatory"]


def test_intro_context_needs_a_citation():
    cited = r"Interventional screens give causal evidence, e.g. \citet{dixit2016}."
    assert words(cited, "sec_intro.tex") == []
    assert words(cited, "sec_methods.tex") == ["Interventional", "causal"]
    assert words("Interventional screens give causal evidence.", "sec_intro.tex") == ["Interventional", "causal"]
    assert words(r"scGPT is a model \citep{cui2024}.", "sec_intro.tex") == ["scGPT"]


def test_allow_words_of_a_wording_macro():
    assert words("orthogonal within the margin", "numbers.tex", allow=("orthogonal",)) == []
    assert words("orthogonal within the margin", "numbers.tex") == ["orthogonal"]


def test_word_allow_entries(monkeypatch):
    monkeypatch.setattr(K, "WORD_ALLOW", [("supp_legacy*.tex", "scGPT", r"the scGPT framing", "legacy section")])
    assert words("we retire the scGPT framing", "supp_legacy_repro.tex") == []
    assert words("we retire the scGPT framing", "sec_results.tex") == ["scGPT"]


# ----------------------------------------------------------------------------- format rules
def test_equation_rules():
    ok = "Text\n\n\\begin{align}\n a &= b \\\\\n c &= d \\nonumber\n\\end{align}\n\nMore\n"
    assert K.scan_equations("sec_m.tex", ok) == []
    bad = ("Text\n\n\\begin{align}\n a &= b \\nonumber\\\\\n c &= d \\nonumber\n\\end{align}\n\n"
           "x $$a$$ and \\[ b \\] and\n\n\\begin{eqnarray}\na\n\\end{eqnarray}\n\nline \\\\[2pt] break\n")
    msgs = [p.message for p in K.scan_equations("sec_m.tex", bad)]
    assert len(msgs) == 4 and "every line of align" in msgs[0] and "$$" in msgs[1] and "\\[" in msgs[2]
    assert "eqnarray" in msgs[3]
    sub = "A\n\n\\begin{subequations}\n\\begin{equation}\na\n\\end{equation}\n\\end{subequations}\n\nB\n"
    assert K.scan_equations("sec_m.tex", sub) == []
    pct = "Text\n%\n\\begin{equation}\n a = b\n\\end{equation}\n %  \nmore text\n"
    assert K.scan_equations("sec_m.tex", pct) == []
    note = "Text\n% the bound\n\\begin{equation}\n a = b\n\\end{equation}\nmore text\n"
    assert [p.message[:22] for p in K.scan_equations("sec_m.tex", note)] == ["no blank or '%' line b",
                                                                            "no blank or '%' line a"]


def test_float_order_with_continued_floats():
    src = ["\\begin{table}", "\\label{tab:a}", "\\end{table}", "\\begin{table}", "\\ContinuedFloat", "\\label{tab:a-b}",
           "\\end{table}", "\\begin{table}", "\\label{tab:b}", "\\end{table}",
           "See \\cref{tab:a-b,tab:b} and \\ref{fig:none}."]
    lines = [K.SrcLine("x.tex", i + 1, t) for i, t in enumerate(src)]
    assert K.scan_float_order(lines) == []
    lines[-1] = K.SrcLine("x.tex", 11, "See \\ref{tab:b} then \\ref{tab:a}.")
    (p,) = K.scan_float_order(lines)
    assert p.kind == "float-order" and "Table 2 (tab:b) is first cited before Table 1 (tab:a)" in p.message


def test_running_head_forms_and_length():
    base = "\\author{A\\textsuperscript{*} University of T\\\"{u}bingen, Germany}\nCorresponding author: a@b.de\n"
    assert K.scan_title_page("main.tex", base + "\\shorttitle{Short}\n") == []
    long = "x" * 76
    (p,) = K.scan_title_page("main.tex", base + f"\\noindent\\textbf{{Running title:}} {long}\n")
    assert p.kind == "running-head" and "76 characters" in p.message
    assert [p.kind for p in K.scan_title_page("main.tex", base)] == ["running-head"]


@pytest.mark.parametrize("aff", [r'T\"ubingen', r'T\"{u}bingen', r'T{\"u}bingen', "T\u00fcbingen", "Tu\u0308bingen",
                                 "Tuebingen"])
def test_affiliation_encodings(aff):
    fm = f"\\author{{A$^{{*}}$, University of {aff}, Germany}}\nCorresponding author: a@b.de\nRunning head: X\n"
    assert K.scan_title_page("main.tex", fm) == []


def test_keywords_forms():
    assert K.keywords("\\keywords{a \\and b \\and c}")[0] == ["a", "b", "c"]
    assert K.keywords("\\noindent\\textbf{Keywords:} a; b; c; d.\n")[0] == ["a", "b", "c", "d"]
    assert K.keywords("no keywords here") is None


def test_latex_words_and_plain():
    assert K.latex_words(r"The \emph{null} has $\pm\Delta$ width \citep{a, b} (1{,}000~cells) -- see.") == \
        ["The", "null", "has", "M", "width", "C", "(1,000", "cells)", "see."]
    assert K.latex_to_plain(r"T\"ubingen~--- \textbf{x}\\ y") == "T\u00fcbingen \u2014 x y"


def test_numbers_tex_parsing():
    defs = K.parse_numbers(NUMBERS)
    assert set(defs) == {"nBlockMinCells", "nAlpha", "wTostOutcome"}
    assert defs["nAlpha"].helper and not defs["nBlockMinCells"].helper
    assert defs["wTostOutcome"].allow_words == ("orthogonal",)
    assert K.expand_macros(r"\nBlockMinCells{} and \nAlpha", defs) == "50 and 0.05"


def test_committed_manuscript_is_checkable():
    """The checker runs on paper/sagmb as committed (whatever its draft state) and reports file:line problems."""
    if not common.PAPER.exists():
        pytest.skip("no paper/sagmb")
    probs = K.check_paper(common.PAPER)
    assert all(isinstance(p, K.Problem) and p.file for p in probs)
