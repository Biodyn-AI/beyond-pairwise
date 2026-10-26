"""Tests of the submission builders ``paper/sagmb/build_declarations.py`` and ``paper/sagmb/build_submission.py``.

    cd repo && python -m pytest -q tests/sagmb/test_builders.py

Everything runs on small fixture .tex/.aux/.docx files in temporary directories.  The official declarations
template (a gitignored copy in ``paper/sagmb/declarations/``) is used only by the ``data`` test; the two
standalone-compile tests need latexmk and pdflatex and are skipped without them.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import shutil
import sys
import types
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PAPER_DIR = REPO / "paper" / "sagmb"


def _load(name: str, path: Path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


bs = _load("sagmb_build_submission", PAPER_DIR / "build_submission.py")
bd = bs.decl                          # the module object build_submission itself uses

HAVE_LATEX = bool(shutil.which("latexmk") and shutil.which("pdflatex"))

# ----------------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------------
LABELS = ["Acknowledgments", "Research ethics", "Informed consent",
          "Author contributions (for double- anonymized journals: please use initials)",
          "Use of Large Language Models, AI and Machine Learning Tools", "Conflict of interest", "Research funding",
          "Data availability", "", ""]


def _mark_format(p, size: int = 24, bold: bool = False) -> None:
    """Give an empty paragraph a paragraph-mark run format (as the official template's TEXT cells have)."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    rpr = OxmlElement("w:rPr")
    if bold:
        rpr.append(OxmlElement("w:b"))
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), str(size))
    rpr.append(sz)
    p._p.get_or_add_pPr().append(rpr)


def make_template(path: Path) -> Path:
    """A small form shaped like the SAGMB template: text, a STATEMENT | TEXT table with two spare rows, text."""
    import docx
    from docx.shared import Pt
    d = docx.Document()
    d.add_paragraph("Please fill in the information requested below.")
    d.add_paragraph("[TEMPLATE]")
    t = d.add_table(rows=1 + len(LABELS), cols=2)
    for c, txt in zip(t.rows[0].cells, ("STATEMENT", "TEXT")):
        r = c.paragraphs[0].add_run(txt)
        r.italic = r.bold = True
    for row, lab in zip(t.rows[1:], LABELS):
        if lab:
            r = row.cells[0].paragraphs[0].add_run(lab)
            r.bold, r.font.size = True, Pt(12)
        else:
            _mark_format(row.cells[0].paragraphs[0], bold=True)
        if lab == "Research funding":            # a cell that already has a run: its format is kept
            r = row.cells[1].paragraphs[0].add_run("placeholder")
            r.italic, r.font.size = True, Pt(10)
        else:
            _mark_format(row.cells[1].paragraphs[0])
    d.add_paragraph("[OPTIONAL STATEMENTS]")
    d.save(str(path))
    return path


MAIN = r"""\documentclass{article}
\usepackage{xr}
\usepackage[authoryear,round]{natbib}
\externaldocument[S-]{supplement}
\graphicspath{{figures/}}
\newcommand{\TS}{Tabula Sapiens}
\providecommand{\TODO}[1]{[TODO: #1]}
\InputIfFileExists{numbers.tex}{}{}
\title{Null models for the \TS{} atlas}
\begin{document}
\begin{abstract}
We study \nDonors{} donors of the \TS{} atlas.
\end{abstract}
\section{Introduction}\label{sec:intro}
Text, see Table~\ref{tab:data}.
\begin{figure}\includegraphics[width=\linewidth]{fig1}\caption{One.}\end{figure}
\begin{figure}\includegraphics{figures/fig2.pdf}\caption{Two.}\end{figure}
\begin{figure}\includegraphics{fig3}\caption{Three.}\end{figure}

\section*{Acknowledgments}
The author thanks K\"onig~et al.\ --- and the ``consortium''. % a private note

Second paragraph: \emph{thanks}.
@ACK@
\section*{Research ethics}
Not applicable.
\section*{Informed consent}
Not applicable.
\section*{Author contributions}
The author has accepted responsibility for the entire content of this manuscript and approved its submission.
\section*{Use of Large Language Models, AI and Machine Learning Tools}
Claude Code (Anthropic) was used to write code.
\section*{Conflict of interest}
The author states no conflict of interest.
\section*{Research funding}
None declared.
\section*{Data availability}
\input{sec_availability}
@AFTER@
\appendix
\section{Symbols}
Not a declaration.
\end{document}
"""
AVAIL = (r"Data of \citet{ts2022} at \url{https://example.org/a_b}; \nCells{} cells (\cref{tab:data}; "
         r"Table~\ref{S-tab:refs}).")
MAIN_AUX = r"""\relax
\bibcite{ts2022}{{1}{2022}{{Tabula Sapiens Consortium}}{{}}}
\newlabel{tab:data}{{2}{3}{Data}{table.2}{}}
\newlabel{tab:data@cref}{{[table][2][]2}{[1][3][]3}}
"""
SUPP_AUX = r"""\relax
\newlabel{tab:refs}{{S3}{1}{References}{table.3}{}}
"""
WANT_ACK = ["The author thanks K\u00f6nig et al. \u2014 and the \u201cconsortium\u201d.", "Second paragraph: thanks."]
WANT_AVAIL = ["Data of Tabula Sapiens Consortium (2022) at https://example.org/a_b; 12,345 cells (table 2; "
              "Table S3)."]


def make_paper(root: Path, ack: str = "", after: str = "", main: str | None = None,
               template: Path | None = None, sha: str | None = None) -> bs.Layout:
    paper = root / "paper"
    (paper / "figures").mkdir(parents=True, exist_ok=True)
    (paper / "main.tex").write_text((main or MAIN).replace("@ACK@", ack).replace("@AFTER@", after))
    (paper / "sec_availability.tex").write_text(AVAIL + "\n")
    (paper / "numbers.tex").write_text("% generated\n\\newcommand{\\nDonors}{24}\n\\newcommand{\\nCells}{12{,}345}\n")
    (paper / "main.aux").write_text(MAIN_AUX)
    (paper / "supplement.aux").write_text(SUPP_AUX)
    tmpl = template or make_template(root / "template.docx")
    return bs.Layout(paper=paper, out=paper / "submission", template=tmpl, template_sha256=sha)


@pytest.fixture
def layout(tmp_path) -> bs.Layout:
    return make_paper(tmp_path)


# ----------------------------------------------------------------------------
# LaTeX -> plain text
# ----------------------------------------------------------------------------


def _ctx() -> bd.TexContext:
    refs = bd.Refs(labels={"tab:data": ["2", "5", "Data"], "S-tab:refs": ["S3", "2", ""], "eq:z": ["4", "3", ""]},
                   types={"tab:data": "table"},
                   cites={"ts": ["1", "2022", "{Tabula Sapiens Consortium}", "{}"],
                          "k": ["2", "2019a", "K{\\\"o}nig et~al.", "K{\\\"o}nig, Smith and Jones"]},
                   prefixes=["S-"])
    macros = {"nDonors": "24", "nCells": "12{,}345", "nSmall": r"\ensuremath{1.2\times10^{-3}}",
              "nNest": r"\nDonors{} donors"}
    return bd.TexContext(macros=macros, refs=refs)


@pytest.mark.parametrize("tex, want", [
    (r"K\"onig~et al.\ and Fran\c{c}ois --- a ``quote'' -- 5--10\%. % note", "K\u00f6nig et al. and Fran\u00e7ois "
     "\u2014 a \u201cquote\u201d \u2013 5\u201310%."),
    (r"T\"ubingen, \'{\i}, \v{S}, \ss{}, na\"{\i}ve, \LaTeX{} and 10$^{6}$, x$_{i}$, R$^2$, {\em e}.",
     "T\u00fcbingen, \u00ed, \u0160, \u00df, na\u00efve, LaTeX and 10\u2076, x\u1d62, R\u00b2, e."),
    (r"\url{https://example.org/a_b~c}, \href{https://doi.org/10.6084/m9.figshare.1}{figshare}, "
     r"\href{https://doi.org/10.5281/zenodo.7}{10.5281/zenodo.7}, \href{mailto:a@b.de}{a@b.de}.",
     "https://example.org/a_b~c, figshare (https://doi.org/10.6084/m9.figshare.1), https://doi.org/10.5281/zenodo.7, "
     "a@b.de."),
    (r"\citet{ts}; \citep[see][p.~3]{ts,k}; \citeauthor{k}; \citeyearpar{k}; \citet*{k}.",
     "Tabula Sapiens Consortium (2022); (see Tabula Sapiens Consortium, 2022; K\u00f6nig et al., 2019a, p. 3); "
     "K\u00f6nig et al.; (2019a); K\u00f6nig, Smith and Jones (2019a)."),
    (r"Table~\ref{tab:data}, \Cref{tab:data}, \cref{tab:data,S-tab:refs}, \eqref{eq:z}.",
     "Table 2, Table 2, tables 2 and S3, (4)."),
    (r"\nDonors{} donors, \nCells{} cells; $p < \nSmall$; \nNest.",
     "24 donors, 12,345 cells; p < 1.2\u00d710\u207b\u00b3; 24 donors."),
    (r"\textbf{\texttt{reproduce\_all.py}} \& \#1", "reproduce_all.py & #1"),
])
def test_tex_to_text(tex, want):
    assert bd.tex_to_paragraphs(tex, _ctx()) == [want]


def test_paragraphs_and_lists():
    tex = "One.\n\n  Two \\emph{x}.\\par Three.\n\\begin{itemize}\\item a \\item[--] b\\end{itemize}" \
          "\\begin{enumerate}\\item c\\item d\\end{enumerate}"
    assert bd.tex_to_paragraphs(tex, _ctx()) == ["One.", "Two x.", "Three.", "\u2022 a", "\u2013 b", "1. c", "2. d"]


@pytest.mark.parametrize("tex, msg", [
    (r"\foo{x}", "unconverted"), (r"\ref{nolabel}", "label 'nolabel'"), (r"\citep{nokey}", "citation 'nokey'"),
    ("a & b", "unconverted"), (r"\MissingInput{sec_x}", "file not found"), (r"x\footnote{y}", "unconverted"),
    (r"\TODO{confirm}", "open \\TODO"), (r"\cref{zz}", "label 'zz'"),
])
def test_conversion_fails_loudly(tex, msg):
    with pytest.raises(bd.DeclarationsError, match=None) as e:
        bd.tex_to_paragraphs(tex, _ctx())
    assert msg in str(e.value)


def test_lenient_mode_and_draft_todo():
    assert bd.tex_to_paragraphs(r"\foo{x} y \ref{nolabel}", _ctx(), strict=False) == ["x y ??"]
    ctx = _ctx()
    ctx.allow_todo = True
    assert bd.tex_to_paragraphs(r"A. \TODO{confirm ``this''}", ctx) == ["A. [TODO: confirm \u201cthis\u201d]"]


def test_comments_follow_tex():
    s = "a %c\n  b\nc % d\n\ne 5\\% f \\\\% g\nh"
    assert bd.strip_comments(s) == "a b\nc \n\ne 5\\% f \\\\h"


def test_macros_inputs_and_aux(tmp_path):
    (tmp_path / "x.tex").write_text("X % hidden\n")
    tex = r"\newcommand{\a}{A}\newcommand\b{B}\newcommand{\c}[1]{#1}\def\d{D}\providecommand{\e}{\a E}"
    assert bd.parse_macros(tex) == {"a": "A", "b": "B", "d": "D", "e": r"\a E"}
    out = bd.inline_inputs(r"[\input{x}][\InputIfFileExists{y.tex}{yes}{no}][\InputIfFileExists{x}{yes}{no}]"
                           r"[\input{missing}]", tmp_path)
    assert out == "[X ][no][X yes][\\MissingInput{missing}]"
    (tmp_path / "m.aux").write_text(MAIN_AUX + "\\@input{part.aux}\n")
    (tmp_path / "part.aux").write_text("\\newlabel{fig:p}{{7}{9}}\n")
    refs = bd.parse_aux(tmp_path / "m.aux")
    assert refs.labels["tab:data"][0] == "2" and refs.types["tab:data"] == "table"
    assert refs.labels["fig:p"] == ["7", "9"]
    assert refs.cites["ts2022"][:2] == ["1", "2022"]


# ----------------------------------------------------------------------------
# Declarations from the manuscript
# ----------------------------------------------------------------------------


def test_manuscript_statements(layout):
    st = bd.manuscript_statements(layout.declarations())
    assert list(st) == [lab for lab, _t, _m in bd.DECLARATIONS]
    assert st["Acknowledgments"] == WANT_ACK
    assert st["Data availability"] == WANT_AVAIL
    assert st["Use of Large Language Models"] == ["Claude Code (Anthropic) was used to write code."]


@pytest.mark.parametrize("edit, msg", [
    (lambda m: m.replace(r"\section*{Research ethics}", r"\section*{Ethics}"), "Research ethics} not found"),
    (lambda m: m.replace(r"\section*{Acknowledgments}", r"\section*{Acknowledgements}"), "spelling"),
    (lambda m: m.replace("@AFTER@", "\\section*{Research ethics}\nAgain.\n@AFTER@"), "more than once"),
    (lambda m: m.replace("@AFTER@", "\\section*{Informed consent}\nX.\n").replace(
        "\\section*{Informed consent}\nNot applicable.\n", ""), "template order"),
    (lambda m: m.replace("\\section*{Conflict of interest}\nThe author states no conflict of interest.",
                         "\\section*{Conflict of interest}\n% nothing yet"), "is empty"),
])
def test_manuscript_structure_errors(tmp_path, edit, msg):
    lay = make_paper(tmp_path, main=edit(MAIN))
    with pytest.raises(bd.DeclarationsError) as e:
        bd.manuscript_statements(lay.declarations())
    assert msg in str(e.value)


def test_build_and_check_roundtrip(layout):
    import docx
    from docx.shared import Pt
    dl = layout.declarations()
    bd.build(dl)
    assert dl.docx.is_file() and dl.txt.is_file()
    assert bd.check(dl) == []
    got = bd.read_back(dl.docx)
    assert got["Acknowledgments"] == WANT_ACK and got["Research funding"] == ["None declared."]
    d = docx.Document(str(dl.docx))
    t = bd._table(d)
    ack = bd._label_rows(t, "Acknowledgments")[0].cells[1]
    assert [p.text for p in ack.paragraphs] == WANT_ACK
    assert all(r.font.size == Pt(12) and not r.bold for p in ack.paragraphs for r in p.runs)   # paragraph mark
    fund = bd._label_rows(t, "Research funding")[0].cells[1].paragraphs[0].runs
    assert len(fund) == 1 and fund[0].italic and fund[0].font.size == Pt(10)                 # the template run
    assert [p.text for p in d.paragraphs] == ["Please fill in the information requested below.", "[TEMPLATE]",
                                              "[OPTIONAL STATEMENTS]"]
    txt = dl.txt.read_text()
    assert "Research funding | None declared." in txt and "\tSecond paragraph: thanks." in txt
    assert d.core_properties.last_modified_by == bd.AUTHOR


def test_check_detects_changes(layout):
    import docx
    dl = layout.declarations()
    bd.build(dl)
    d = docx.Document(str(dl.docx))
    run = bd._label_rows(bd._table(d), "Research ethics")[0].cells[1].paragraphs[0].runs[0]
    run.text = "Approved by the IRB."
    d.save(str(dl.docx))
    probs = bd.check(dl)
    assert any(p.startswith("Research ethics: the form differs") for p in probs)
    assert any("is not the read-back" in p for p in probs)
    bd.build(dl)
    d = docx.Document(str(dl.docx))
    bd._label_rows(bd._table(d), "Research ethics")[0].cells[1].paragraphs[0].runs[0].bold = True
    d.save(str(dl.docx))
    assert any("run formatting differs" in p for p in bd.check(dl))
    bd.build(dl)
    (layout.paper / "sec_availability.tex").write_text("Changed availability.\n")
    assert any(p.startswith("Data availability: the form differs") for p in bd.check(dl))


def test_optional_statement_and_missing_acknowledgments(tmp_path):
    main = MAIN.replace(MAIN[MAIN.index("\\section*{Acknowledgments}"):MAIN.index("\\section*{Research ethics}")], "")
    lay = make_paper(tmp_path, main=main.replace("@AFTER@", "\\section*{Software availability}\n"
                                                            "Code at \\url{https://github.com/x/y}.\n"))
    dl = lay.declarations()
    bd.build(dl)
    assert bd.check(dl) == []
    import docx
    rows = [[c.text for c in r.cells] for r in bd._table(docx.Document(str(dl.docx))).rows]
    assert not any(r[0] == "Acknowledgments" for r in rows)              # removed, as the template asks
    assert ["Software availability", "Code at https://github.com/x/y."] in rows
    assert rows[-1] == ["", ""]                                           # the second spare row stays empty


def test_template_guard(tmp_path):
    lay = make_paper(tmp_path, sha="0" * 64)
    dl = lay.declarations()
    with pytest.raises(bd.DeclarationsError, match="not the official blank form"):
        bd.build(dl)
    assert "not the official blank form" in bd.check(dl)[0]
    lay2 = bs.Layout(paper=lay.paper, out=lay.out, template=tmp_path / "none.docx", template_sha256=None)
    assert "missing" in bd.check(lay2.declarations())[0]


@pytest.mark.data
def test_official_template(tmp_path):
    import docx
    from docx.shared import Pt
    real = PAPER_DIR / "declarations" / bd.TEMPLATE_NAME
    if not real.is_file():
        pytest.skip(f"{real} not present (gitignored copy of the official template)")
    assert bd.common.sha256_file(real) == bd.TEMPLATE_SHA256
    lay = make_paper(tmp_path, template=real, sha=bd.TEMPLATE_SHA256)
    dl = lay.declarations()
    bd.build(dl)
    assert bd.check(dl) == []
    t = bd._table(docx.Document(str(dl.docx)))
    for lab, _title, _m in bd.DECLARATIONS:
        runs = [r for p in bd._label_rows(t, lab)[0].cells[1].paragraphs for r in p.runs]
        assert runs and all(r.font.size == Pt(12) and not r.bold for r in runs)
    assert bd.read_back(dl.docx)["Data availability"] == WANT_AVAIL


def test_cli_check(layout, monkeypatch, capsys):
    dl = layout.declarations()
    monkeypatch.setattr(bd, "Layout", lambda **kw: dl)
    assert bd.main(["--template", str(dl.template)]) == 0
    assert bd.main(["--check", "--template", str(dl.template)]) == 0
    assert "OK" in capsys.readouterr().out


# ----------------------------------------------------------------------------
# Submission folder
# ----------------------------------------------------------------------------


def _tif(path: Path, dpi: int = 300, compression: str | None = "tiff_lzw") -> Path:
    from PIL import Image
    kw = {"dpi": (dpi, dpi)}
    if compression:
        kw["compression"] = compression
    Image.new("RGB", (60, 40), (200, 30, 30)).save(path, **kw)
    return path


ALT_OK = ("Line chart of the rejection rate against the number of donors for four tests; the naive test rises far "
          "above five percent.")


def _figures(paper: Path) -> None:
    fig = paper / "figures"
    _tif(fig / "fig1.tif")
    (fig / "fig1.alt.txt").write_text(ALT_OK + "\n")
    (fig / "fig2.eps").write_text("%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 144 72\n%%EOF\n")
    (fig / "fig2.json").write_text(json.dumps({"alt_text": "Too short."}))
    _tif(fig / "fig3.tif", dpi=72, compression=None)
    _tif(fig / "figS1.tif")
    with open(fig / "alt_text.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([["figure", "alt_text"], ["fig3", ALT_OK], ["figS1", ALT_OK]])
    (paper / "supplement.tex").write_text("\\documentclass{article}\\usepackage{graphicx}\n\\begin{document}\n"
                                          "\\includegraphics{figures/figS1}\n\\end{document}\n")


def test_figures_and_alt_text(layout):
    _figures(layout.paper)
    sel = bs.select_figures(layout)
    assert [p.name for p in sel["files"]] == ["fig1.tif", "fig2.eps", "fig3.tif"]
    assert sel["supplementary"] == ["figS1.tif"] and sel["unreferenced"] == [] and sel["no_file"] == []
    info = {p.name: bs.figure_info(p) for p in sel["files"]}
    assert info["fig1.tif"]["ok"] and info["fig1.tif"]["dpi"] == "300" and info["fig1.tif"]["compression"] == "tiff_lzw"
    assert info["fig2.eps"]["ok"] and info["fig2.eps"]["detail"] == "5.1 x 2.5 cm"
    assert not info["fig3.tif"]["ok"]
    assert "72 dpi" in info["fig3.tif"]["detail"] and "not LZW" in info["fig3.tif"]["detail"]
    table = bs._alt_table(layout.figures)
    assert bs.alt_text(sel["files"][0], table) == (ALT_OK, "fig1.alt.txt")
    assert bs.alt_text(sel["files"][1], table) == ("Too short.", "fig2.json")
    assert bs.alt_text(sel["files"][2], table) == (ALT_OK, "alt_text.csv")
    assert bs.alt_status(ALT_OK) == "ok" and bs.alt_status("") == "missing"
    assert bs.alt_status("Too short.").startswith("short") and bs.alt_status("x" * 151).startswith("long")


def test_one_file_per_figure(layout):
    _figures(layout.paper)
    _tif(layout.figures / "fig2.tif")
    (layout.figures / "fig1.eps").write_text("%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 10 10\n")
    sel = bs.select_figures(layout)
    assert [p.name for p in sel["files"]] == ["fig1.tif", "fig2.tif", "fig3.tif"]
    assert sorted(sel["alternatives"]) == ["fig1.eps", "fig2.eps"]
    assert [p.name for p in bs.select_figures(layout, "eps")["files"]] == ["fig1.eps", "fig2.eps", "fig3.tif"]
    assert len(bs.select_figures(layout, "both")["files"]) == 5


def test_figures_follow_includegraphics(tmp_path):
    """No fallback: files are chosen only by the graphics main.tex includes; other files fail the check."""
    lay = make_paper(tmp_path, main=MAIN.replace("fig1", "panel_a").replace("fig2.pdf", "panel_b.pdf")
                     .replace("fig3", "panel_c"))
    _figures(lay.paper)
    sel = bs.select_figures(lay)
    assert sel["files"] == [] and sel["no_file"] == ["panel_a", "panel_b", "panel_c"]
    assert sel["unreferenced"] == ["fig1.tif", "fig2.eps", "fig3.tif"] and sel["supplementary"] == ["figS1.tif"]
    rep = bs.assemble(lay, compile_check=False, use_checker=False)
    assert not (lay.out / "figures").exists()
    assert any("TIF/EPS files in figures/ that neither main.tex nor supplement.tex includes" in p
               and "fig1.tif, fig2.eps, fig3.tif" in p for p in rep["problems"])
    assert "figure panel_a: included by main.tex but no panel_a.tif/.eps in figures/" in rep["missing"]


def test_stray_figure_file_is_not_submitted(layout):
    _figures(layout.paper)
    _tif(layout.figures / "fig1_test.tif")
    sel = bs.select_figures(layout)
    assert [p.name for p in sel["files"]] == ["fig1.tif", "fig2.eps", "fig3.tif"]
    assert sel["unreferenced"] == ["fig1_test.tif"]
    rep = bs.assemble(layout, compile_check=False, use_checker=False)
    assert not rep["ok"] and not (layout.out / "figures" / "fig1_test.tif").exists()
    assert any("fig1_test.tif (include them or remove them)" in p for p in rep["problems"])
    text = (layout.out / "SUBMISSION_CHECKLIST.md").read_text()
    assert "Figure files included by neither document (FAILED, not submitted): fig1_test.tif" in text
    assert "Supplementary figure files (inside supplement.pdf, not submitted separately): figS1.tif" in text


def test_main_without_graphics_and_computed_names(tmp_path):
    main = (MAIN.replace("\\includegraphics[width=\\linewidth]{fig1}", "\\includegraphics{\\figdir/fig1}")
            .replace("\\begin{figure}\\includegraphics{figures/fig2.pdf}\\caption{Two.}\\end{figure}\n", "")
            .replace("\\begin{figure}\\includegraphics{fig3}\\caption{Three.}\\end{figure}\n", ""))
    lay = make_paper(tmp_path, main=main)
    sel = bs.select_figures(lay)
    assert sel["main_graphics"] == [] and sel["computed"] == ["main.tex: \\figdir/fig1"]
    rep = bs.assemble(lay, compile_check=False, use_checker=False)
    assert any(m.startswith("figures: main.tex includes no graphic yet") for m in rep["missing"])
    assert any("computed name" in p for p in rep["problems"])


def test_source_files_and_zip(layout):
    paper = layout.paper
    (paper / "figures" / "fig1.pdf").write_bytes(b"%PDF-1.4 fake")
    (paper / "figures" / "fig2.pdf").write_bytes(b"%PDF-1.4 fake")
    (paper / "figures" / "fig3.png").write_bytes(b"png")
    (paper / "unused.tex").write_text("not needed\n")
    (paper / "supplement.tex").write_text("\\documentclass{article}\\usepackage{local}\n\\begin{document}\n"
                                          "\\input{tables/tabS1}\n\\bibliography{refs}\n\\end{document}\n")
    (paper / "local.sty").write_text("% local style\n\\ProvidesPackage{local}\n")
    (paper / "tables").mkdir()
    (paper / "tables" / "tabS1.tex").write_text("% generated from data/sagmb/tables/x.csv\n"
                                                "\\begin{tabular}{l}x\\end{tabular}\n")
    (paper / "refs.bib").write_text("@misc{a, title={A}}\n")
    files, unresolved, how = bs.source_files(layout)
    rel = [f.relative_to(paper.resolve()).as_posix() for f in files]
    assert rel == ["figures/fig1.pdf", "figures/fig2.pdf", "figures/fig3.png", "local.sty", "main.tex",
                   "numbers.tex", "refs.bib", "sec_availability.tex", "supplement.tex", "tables/tabS1.tex"]
    assert unresolved == [] and len(how) == 2
    zp = layout.out / "latex_source.zip"
    layout.out.mkdir()
    assert bs.build_zip(layout, files, zp) == len(files) + 1
    with zipfile.ZipFile(zp) as z:
        assert sorted(z.namelist()) == sorted(rel + ["README_LATEX.txt"])
        tab = z.read("tables/tabS1.tex").decode()
        readme = z.read("README_LATEX.txt").decode()
        assert all(i.date_time == bs.ZIP_DATE for i in z.infolist())
    assert "generated from" not in tab and tab.startswith("\\begin{tabular}")
    assert "latexmk -pdf supplement.tex\n    latexmk -pdf main.tex\n    latexmk -pdf -g supplement.tex" in readme
    # a current recorder file adds what the \input chain cannot see; a generated file is never added
    (paper / "extra.tex").write_text("x\n")
    (paper / "main.fls").write_text(f"PWD {paper}\nINPUT main.tex\nINPUT extra.tex\nINPUT main.aux\n"
                                    "INPUT /usr/share/texmf/article.cls\n")
    rel2 = [f.relative_to(paper.resolve()).as_posix() for f in bs.source_files(layout)[0]]
    assert "extra.tex" in rel2 and "main.aux" not in rel2 and "unused.tex" not in rel2
    # what TeX would not find is reported, not silently dropped
    (paper / "sec_availability.tex").write_text("\\input{nothere}\n\\includegraphics{../outside}\n")
    (paper.parent / "outside.png").write_bytes(b"png")
    assert bs.source_files(layout)[1] == ["\\input{nothere} in sec_availability.tex: file not found",
                                          "\\includegraphics{../outside} in sec_availability.tex: outside paper/"]


def test_compile_order():
    assert bs.compile_order(["main"]) == [["main.tex"]]
    assert bs.compile_order(["supplement", "main"]) == [["supplement.tex"], ["main.tex"], ["-g", "supplement.tex"],
                                                        ["-g", "main.tex"]]


def test_log_summary(tmp_path):
    long = "LaTeX Warning: Reference `fig:a-very-long-label-that-wraps' on page 3 undefined on input li"
    long = long.ljust(79, "x")[:79]
    log = ("This is pdfTeX\n! Undefined control sequence.\nl.12 \\foo\n" + long + "\nne 45.\n"
           "LaTeX Warning: Reference `tab:b' on page 4 undefined on input line 50.\n"
           "Package natbib Warning: Citation `smith2020' on page 2 undefined on input line 9.\n"
           "LaTeX Warning: There were undefined references.\nOverfull \\hbox (1.0pt too wide)\n"
           "Underfull \\vbox (badness 10000)\n")
    (tmp_path / "x.log").write_text(log)
    s = bs.log_summary(tmp_path / "x.log")
    assert s["errors"] == ["! Undefined control sequence."]
    assert "tab:b" in s["undefined_refs"] and s["undefined_cites"] == ["smith2020"] and s["undefined_flag"]
    assert s["overfull"] == 1 and s["underfull"] == 1
    assert bs.log_summary(tmp_path / "none.log") == {"exists": False}


def _fake_checker(monkeypatch, **funcs) -> types.ModuleType:
    """Install a stand-in ``sagmb.paper_assets.checker`` with the given functions."""
    pkg = types.ModuleType("sagmb.paper_assets")
    chk = types.ModuleType("sagmb.paper_assets.checker")
    for k, v in funcs.items():
        setattr(chk, k, v)
    pkg.checker = chk
    monkeypatch.setitem(sys.modules, "sagmb.paper_assets", pkg)
    monkeypatch.setitem(sys.modules, "sagmb.paper_assets.checker", chk)
    return chk


def test_abstract_count(layout, monkeypatch):
    a = bs.abstract_count(layout, use_checker=False)
    assert a["words"] == 9 and "plain-text" in a["method"]
    chk = _fake_checker(monkeypatch, abstract_word_count=lambda paper: 123 if Path(paper) == layout.paper else -1)
    a = bs.abstract_count(layout)
    assert a["words"] == 123 and a["method"] == "sagmb.paper_assets.checker.abstract_word_count"
    chk.abstract_word_count = lambda paper: (_ for _ in ()).throw(RuntimeError("broken"))
    a = bs.abstract_count(layout)
    assert a["words"] == 9 and "broken" in a["note"]          # falls back to the plain-text count


def test_abstract_count_from_checker_parts(layout, monkeypatch):
    seen = {}

    def expand(text, defs):
        seen["defs"] = defs
        return text.replace("\\nX", "four words in macro")

    _fake_checker(monkeypatch, abstract_source=lambda paper: ("sec_abstract.tex", "We have \\nX here.", 0),
                  parse_numbers=lambda text: {"numbers": text}, expand_macros=expand,
                  latex_words=lambda t: t.split(), strip_comments=lambda t: t)
    a = bs.abstract_count(layout)
    assert a["words"] == 7 and "as check_paper counts it" in a["method"]
    assert "nDonors" in seen["defs"]["numbers"]                 # the paper's numbers.tex was passed on


def test_checker_problems_in_checklist(layout, monkeypatch):
    class P:
        def __init__(self, s):
            self.s = s

        def __str__(self):
            return self.s

    _fake_checker(monkeypatch, check_paper=lambda paper: [P("sec_a.tex:3: [literal-number] 12 in prose"),
                                                          P("main.tex:1: [keywords] 2 keywords"),
                                                          P("sec_b.tex:9: [literal-number] 7 in prose")],
                  abstract_word_count=lambda paper: 50)
    rep = bs.assemble(layout, compile_check=False)
    assert "manuscript checker: 3 problems (keywords 1, literal-number 2; list under Checks)" in rep["problems"]
    text = (layout.out / "SUBMISSION_CHECKLIST.md").read_text()
    assert "  - main.tex:1: [keywords] 2 keywords" in text and "Abstract: 50 words" in text
    _fake_checker(monkeypatch)                                  # a checker without check_paper
    rep = bs.assemble(layout, compile_check=False)
    assert any(m.startswith("manuscript checker not run") for m in rep["missing"])


def test_assemble_on_empty_paper(tmp_path):
    lay = bs.Layout(paper=tmp_path / "paper", out=tmp_path / "paper" / "submission", template=tmp_path / "t.docx",
                    template_sha256=None)
    rep = bs.assemble(lay, compile_check=False, use_checker=False)
    assert not rep["ok"]
    text = (lay.out / "SUBMISSION_CHECKLIST.md").read_text()
    for needle in ("**Overall: FAIL**", "MISSING: manuscript.pdf", "MISSING: supplement.pdf",
                   "MISSING: cover_letter.pdf", "MISSING: SAGMB_Ethical_and_Legal_Declarations.docx",
                   "MISSING: latex_source.zip", "MISSING: figures", "Suggested referees", "No concurrent submission"):
        assert needle in text, needle


def test_assemble_fixture(layout):
    _figures(layout.paper)
    (layout.paper / "main.pdf").write_bytes(b"%PDF-1.4\n")
    (layout.paper / "cover_letter.tex").write_text("\\documentclass{letter}\\begin{document}\\today\\end{document}\n")
    (layout.out).mkdir(parents=True)
    (layout.out / "supplement.pdf").write_bytes(b"stale copy from an earlier run")
    rep = bs.assemble(layout, compile_check=False, use_checker=False)
    out = layout.out
    assert (out / "manuscript.pdf").is_file() and not (out / "supplement.pdf").exists()
    assert sorted(p.name for p in (out / "figures").iterdir()) == ["fig1.tif", "fig2.eps", "fig3.tif"]
    rows = list(csv.DictReader(open(out / "alt_text.csv")))
    assert [(r["file"], r["status"], r["source"]) for r in rows] == [
        ("fig1.tif", "ok", "fig1.alt.txt"), ("fig2.eps", "short (10 < 100)", "fig2.json"),
        ("fig3.tif", "ok", "alt_text.csv")]
    assert bd.check(layout.declarations()) == []
    assert (out / "latex_source.zip").is_file()
    assert rep["abstract"]["words"] == 9
    text = (out / "SUBMISSION_CHECKLIST.md").read_text()
    assert "Null models for the Tabula Sapiens atlas" in text
    assert "| `SAGMB_Ethical_and_Legal_Declarations.docx` |" in text and "| ok |" in text
    assert "FAILED: figure fig3.tif: 72 dpi < 300; compression raw, not LZW" in text
    assert "FAILED: figure fig2.eps: alt text short" in text
    assert "is dated with `\\today`" in text and "No Zenodo DOI" in text
    assert "not found in main.tex; add it to the title page" in text
    assert "Abstract: 9 words (limit 200; within the limit)" in text


def test_assemble_draft_and_failed_declarations(tmp_path):
    lay = make_paper(tmp_path, ack="\\TODO{author to confirm the design decisions}")
    rep = bs.assemble(lay, compile_check=False, use_checker=False)
    row = next(r for r in rep["files"] if r["file"].endswith(".docx"))
    assert row["status"] == "DRAFT"
    assert "[TODO: author to confirm the design decisions]" in lay.declarations().txt.read_text()
    assert any("open \\TODO" in p for p in rep["problems"])
    # a later failure (undefined citation) removes the old form instead of leaving it in the folder
    (lay.paper / "main.aux").write_text(MAIN_AUX.replace("\\bibcite", "%"))
    rep = bs.assemble(lay, compile_check=False, use_checker=False)
    assert not lay.declarations().docx.exists()
    assert any("citation 'ts2022'" in m for m in rep["missing"])


TINY = r"""\documentclass{article}
\usepackage{graphicx}
\graphicspath{{figures/}}
% a provenance note with a path /Users/someone/biodyn-work that must not reach the zip
\InputIfFileExists{numbers.tex}{}{}
\begin{document}
\section{One}\label{sec:one}
We study \nDonors{} donors (Section~\ref{sec:one}).
\input{sec_a}
\includegraphics[width=1cm]{fig1}
\end{document}
"""


@pytest.mark.skipif(not HAVE_LATEX, reason="latexmk/pdflatex not installed")
def test_zip_compiles_standalone(tmp_path):
    paper = tmp_path / "paper"
    (paper / "figures").mkdir(parents=True)
    (paper / "main.tex").write_text(TINY)
    (paper / "sec_a.tex").write_text("% generated\nSecond file.\n")
    (paper / "numbers.tex").write_text("\\newcommand{\\nDonors}{24}\n")
    _tif(paper / "figures" / "fig1.tif")
    from PIL import Image
    Image.new("RGB", (20, 20), (0, 0, 255)).save(paper / "figures" / "fig1.png")
    (paper / "notes.tex").write_text("unused\n")
    lay = bs.Layout(paper=paper, out=paper / "submission", template=tmp_path / "t.docx", template_sha256=None)
    lay.out.mkdir()
    files, unresolved, _how = bs.source_files(lay)
    assert [f.name for f in files] == ["fig1.png", "main.tex", "numbers.tex", "sec_a.tex"] and not unresolved
    zp = lay.out / "latex_source.zip"
    bs.build_zip(lay, files, zp)
    chk = bs.check_zip(zp, lay, timeout=600)
    assert chk["ran"] and [r["exit"] for r in chk["runs"]] == [0]
    m = chk["docs"]["main"]
    assert m["errors"] == [] and m["undefined_refs"] == [] and not m["undefined_flag"] and m["pages"] == 1
    assert m["same_text"] is None                     # no paper/main.pdf to compare with
    scan = bs.scan_zip(zp)
    assert scan["comment_lines"] == [] and scan["artefact_hits"] == []
    assert bs.zip_problems(chk) == [] and bs.scan_problems(scan) == []


@pytest.mark.skipif(not HAVE_LATEX, reason="latexmk/pdflatex not installed")
def test_zip_compile_failure_is_reported(tmp_path):
    paper = tmp_path / "paper"
    paper.mkdir()
    (paper / "main.tex").write_text("\\documentclass{article}\\begin{document}\\undefinedmacro TODO\\end{document}\n")
    lay = bs.Layout(paper=paper, out=paper / "submission", template=tmp_path / "t.docx", template_sha256=None)
    lay.out.mkdir()
    zp = lay.out / "latex_source.zip"
    bs.build_zip(lay, bs.source_files(lay)[0], zp)
    probs = bs.zip_problems(bs.check_zip(zp, lay, timeout=600))
    assert any("latexmk exit codes" in p for p in probs)
    assert any("LaTeX errors" in p and "Undefined control sequence" in p for p in probs)
    assert any("draft markers" in p and "main.tex:1: TODO" in p for p in bs.scan_problems(bs.scan_zip(zp)))


# ----------------------------------------------------------------------------
# Review fixes: every open marker at once, the zip scan without a compile, --build-dir
# ----------------------------------------------------------------------------


def _todo_paper(tmp_path) -> bs.Layout:
    """Open markers in three declaration sections (one in an \\input file), as in the S0 manuscript."""
    main = MAIN.replace("Claude Code (Anthropic) was used to write code.",
                        "Claude Code was used. \\TODO{confirm the review sentence}")
    lay = make_paper(tmp_path, ack="\\TODO{thank the reviewers}", main=main)
    (lay.paper / "sec_availability.tex").write_text(AVAIL + "\n\n\\TODO{Zenodo DOI} and \\TODO{archive location}\n")
    return lay


def test_all_open_todos_reported_at_once(tmp_path):
    lay = _todo_paper(tmp_path)
    with pytest.raises(bd.OpenTodoError) as e:
        bd.manuscript_statements(lay.declarations())
    assert e.value.problems == [
        "\\section*{Acknowledgments}: open \\TODO{thank the reviewers}",
        "\\section*{Use of Large Language Models, AI and Machine Learning Tools}: open "
        "\\TODO{confirm the review sentence}",
        "\\section*{Data availability}: open \\TODO{Zenodo DOI}",
        "\\section*{Data availability}: open \\TODO{archive location}"]
    assert str(e.value).startswith("4 open \\TODO markers in the declaration sections")
    st = bd.manuscript_statements(lay.declarations(), draft=True)
    assert st["Data availability"][-1] == "[TODO: Zenodo DOI] and [TODO: archive location]"
    dl = lay.declarations()
    bd.build(dl, draft=True)
    probs = bd.check(dl)
    assert len(probs) == 4 and all(p.startswith("manuscript: \\section*{") and "open \\TODO" in p for p in probs)


def test_conversion_errors_and_todos_collected(tmp_path):
    lay = make_paper(tmp_path, ack="\\TODO{thank}", main=MAIN.replace("None declared.", "None \\foo{x}."))
    with pytest.raises(bd.DeclarationsError) as e:
        bd.manuscript_statements(lay.declarations(), draft=True)     # a draft cannot hide a conversion error
    assert not isinstance(e.value, bd.OpenTodoError)
    assert len(e.value.problems) == 2
    assert e.value.problems[0].startswith("\\section*{Research funding}: unconverted LaTeX ['\\\\foo'")
    assert e.value.problems[1] == "\\section*{Acknowledgments}: open \\TODO{thank}"


def test_failing_section_still_lists_its_todos(tmp_path):
    """An undefined citation in Data availability does not hide the markers of that section."""
    lay = make_paper(tmp_path)
    (lay.paper / "sec_availability.tex").write_text("At \\TODO{DOI} \\citep{nokey}, \\TODO{record}.\n")
    with pytest.raises(bd.DeclarationsError) as e:
        bd.manuscript_statements(lay.declarations())
    assert [p.split(": ", 1)[1][:24] for p in e.value.problems] == ["citation 'nokey' not in ",
                                                                   "open \\TODO{DOI}", "open \\TODO{record}"]
    probs = bd.check(lay.declarations())          # no form yet: the check still lists the manuscript problems
    assert probs[0].startswith("SAGMB_Ethical_and_Legal_Declarations.docx missing") and len(probs) == 4
    rep = bs.assemble(lay, compile_check=False, use_checker=False)
    docx_missing = [m for m in rep["missing"] if m.startswith("SAGMB_Ethical_and_Legal_Declarations.docx")]
    assert len(docx_missing) == 3 and "citation 'nokey'" in docx_missing[0]
    rep = bs.assemble(lay, compile_check=False, use_checker=False, declarations=False)
    assert sum(p.startswith("declarations: manuscript:") for p in rep["problems"]) == 3


def test_cli_reports_every_todo(tmp_path, monkeypatch, capsys):
    lay = _todo_paper(tmp_path)
    dl = lay.declarations()
    monkeypatch.setattr(bd, "Layout", lambda **kw: dl)
    assert bd.main(["--template", str(dl.template)]) == 1
    out = capsys.readouterr().out
    assert out.count("[declarations] ERROR: \\section*{") == 4 and "not written (4 problem(s))" in out
    assert bd.main(["--draft", "--template", str(dl.template)]) == 1      # the draft is written, the check fails
    out = capsys.readouterr().out
    assert out.count("open \\TODO") == 4 and dl.docx.is_file()


def _zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    return path


def test_scan_zip_reads_every_text_member(tmp_path):
    zp = _zip(tmp_path / "s.zip", {
        "main.tex": b"\\providecommand{\\TODO}[1]{\\textcolor{red}{[TODO: #1]}}\nText \\TODO{fix}.\n",
        "local.sty": b"% from /Users/someone/biodyn-work\n\\ProvidesPackage{local}\n",
        "README_LATEX.txt": b"Build in paper/sagmb.\n",
        "refs.bib": b"@misc{a, note={FIXME}}\n",
        "figures/fig1.png": b"\x89PNG TODO",                     # binary: not scanned
        "figures/fig1.pdf": b"%PDF-1.4 /Users/x",
    })
    sc = bs.scan_zip(zp)
    assert sc["members"] == 6 and sorted(sc["text_members"]) == ["README_LATEX.txt", "local.sty", "main.tex",
                                                                  "refs.bib"]
    assert sc["comment_lines"] == ["local.sty:1"]
    assert sc["artefact_hits"] == ["main.tex:2: TODO", "local.sty:1: /Users/", "local.sty:1: biodyn-work",
                                   "README_LATEX.txt:1: paper/sagmb", "refs.bib:1: FIXME"]
    probs = bs.scan_problems(sc)
    assert probs[0].startswith("1 full-line comments left") and probs[1].startswith("5 draft markers")
    clean = _zip(tmp_path / "c.zip", {"main.tex": b"\\newcommand{\\TODO}[1]{[TODO: #1]}\nDone.\n"})
    assert bs.scan_problems(bs.scan_zip(clean)) == []


def test_zip_scan_runs_without_compile(tmp_path):
    lay = make_paper(tmp_path, main=MAIN.replace("We study", "\\TODO{result sentences} We study"))
    (lay.paper / "local.sty").write_text("\\ProvidesPackage{local}\n% provenance /Users/someone\n")
    (lay.paper / "main.tex").write_text((lay.paper / "main.tex").read_text()
                                        .replace("\\usepackage{xr}", "\\usepackage{xr}\\usepackage{local}"))
    rep = bs.assemble(lay, compile_check=False, use_checker=False)
    zprobs = [p for p in rep["problems"] if p.startswith("latex_source.zip:")]
    assert any("draft markers or repository paths" in p and "main.tex:" in p and "TODO" in p for p in zprobs)
    assert not any("local.sty" in h for h in rep["zip_scan"]["artefact_hits"])    # its comment line was stripped
    text = (lay.out / "SUBMISSION_CHECKLIST.md").read_text()
    assert "- Scan of `latex_source.zip`" in text and "README_LATEX.txt included" in text
    assert "Standalone compile of `latex_source.zip`: not run (skipped with --skip-compile)" in text
    with zipfile.ZipFile(lay.out / "latex_source.zip") as z:
        assert "/Users/" not in z.read("local.sty").decode()


def _build_copy(lay: bs.Layout, build: Path) -> bs.Layout:
    """Copy the paper to ``build`` as the README does, move the build products there, return the layout."""
    shutil.copytree(lay.paper, build, copy_function=shutil.copy2)
    for name in ("main.aux", "supplement.aux"):
        (lay.paper / name).unlink()
    (build / "main.pdf").write_bytes(b"%PDF-1.4\n")
    (build / "main.log").write_text("LaTeX Warning: Citation `zz' on page 1 undefined on input line 3.\n")
    return bs.Layout(paper=lay.paper, out=lay.out, template=lay.template, template_sha256=None, build=build)


def test_declarations_read_aux_in_build_dir(tmp_path):
    lay = _build_copy(make_paper(tmp_path), tmp_path / "build")
    in_place = bd.Layout(paper=lay.paper, template=lay.template, out_dir=lay.out, template_sha256=None)
    with pytest.raises(bd.DeclarationsError) as e:
        bd.manuscript_statements(in_place)
    assert "citation 'ts2022' not in the .aux" in str(e.value) and "--build-dir" in str(e.value)
    st = bd.manuscript_statements(lay.declarations())
    assert st["Data availability"] == WANT_AVAIL                      # main.aux and supplement.aux of the copy
    missing = bd.Layout(paper=lay.paper, template=lay.template, out_dir=lay.out, template_sha256=None,
                        build=tmp_path / "nowhere")
    with pytest.raises(bd.DeclarationsError, match="build directory"):
        bd.manuscript_statements(missing)


def test_submission_reads_build_dir(tmp_path):
    lay = _build_copy(make_paper(tmp_path), tmp_path / "build")
    rep = bs.assemble(lay, compile_check=False, use_checker=False)
    assert (lay.out / "manuscript.pdf").read_bytes() == b"%PDF-1.4\n"
    assert next(r for r in rep["files"] if r["file"] == "manuscript.pdf")["status"] == "ok"
    assert any(m.startswith(f"supplement.pdf: supplement.pdf not found in {lay.build_dir}") for m in rep["missing"])
    assert bd.check(lay.declarations()) == []
    text = (lay.out / "SUBMISSION_CHECKLIST.md").read_text()
    assert f"the build directory `{lay.build_dir}`" in text
    assert f"## LaTeX warnings of the compiled documents in {lay.build_dir}" in text
    assert "- main: errors 0, undefined references 0, undefined citations 1" in text
    # the build copy no longer matches the sources: the PDF is reported as stale
    (lay.paper / "sec_availability.tex").write_text("Changed.\n")
    rep = bs.assemble(lay, compile_check=False, use_checker=False, declarations=False)
    assert next(r for r in rep["files"] if r["file"] == "manuscript.pdf")["status"] == "stale"
    assert any("compiled from sources that differ from paper/sagmb: sec_availability.tex" in p
               for p in rep["problems"])


def test_recorded_dependencies_in_build_copy(tmp_path):
    lay = _build_copy(make_paper(tmp_path), tmp_path / "build")
    b = lay.build_dir
    (lay.paper / "extra.tex").write_text("x\n")
    (b / "extra.tex").write_text("x\n")
    (b / "made_by_build.tex").write_text("y\n")
    (b / "main.fls").write_text(f"PWD {b}\nINPUT main.tex\nINPUT {b}/extra.tex\nINPUT made_by_build.tex\n"
                                "INPUT main.aux\nINPUT submission/old.tex\n")
    rec = bs.recorded_dependencies(lay.paper, "main", exclude=(lay.out,), build_dir=b)
    assert rec == {(lay.paper / "main.tex").resolve(), (lay.paper / "extra.tex").resolve()}
    files = bs.source_files(lay)[0]
    assert (lay.paper / "extra.tex").resolve() in files and not any(_f.is_relative_to(b.resolve()) for _f in files)


def test_cli_build_dir(tmp_path, monkeypatch, capsys):
    lay = _build_copy(make_paper(tmp_path), tmp_path / "build")
    real_bs, real_bd = bs.Layout, bd.Layout
    base = dict(paper=lay.paper, out=lay.out, template=lay.template, template_sha256=None)
    monkeypatch.setattr(bs, "Layout", lambda **kw: real_bs(**{**base, **kw}))
    monkeypatch.setattr(bd, "Layout", lambda **kw: real_bd(**{"paper": lay.paper, "out_dir": lay.out,
                                                               "template_sha256": None, **kw}))
    _fake_checker(monkeypatch, abstract_word_count=lambda paper: 9, check_paper=lambda paper: [])
    assert bd.main(["--build-dir", str(lay.build_dir), "--template", str(lay.template)]) == 0
    assert "OK" in capsys.readouterr().out
    assert bs.main(["--build-dir", str(lay.build_dir), "--skip-compile"]) == 1
    out = capsys.readouterr().out
    assert "MISSING: supplement.pdf: supplement.pdf not found in" in out
    assert (lay.out / "manuscript.pdf").is_file()
    with pytest.raises(SystemExit):
        bs.main(["--build-dir", str(tmp_path / "nowhere")])
