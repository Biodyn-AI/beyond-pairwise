"""Tests of the per-document reference lists and the reference rules (sagmb.paper_assets.bibliography).

* parsing keeps the comments directly above an entry, ignores commented-out entries inside and after the
  environment and the master's header comments;
* an entry that cites other entries (a ``[data]`` entry and its paper) brings them into the list, and they are
  not uncited;
* citations are collected over ``\\input`` files with optional arguments and several keys, comments excluded;
* a generated list holds exactly the cited entries, verbatim and in master order, and no environment when
  nothing is cited;
* the checker rules: placeholders of the master (not of a generated copy), uncited entries, undefined keys and
  stale generated lists; ``\\nocite{*}`` prints everything on purpose;
* ``build`` writes and ``--check`` detects a stale list; the committed master parses, and every citation of
  the committed manuscript and supplement is in it.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_paper_assets_bibliography.py``
"""
from __future__ import annotations

from pathlib import Path

import pytest

from sagmb import common
from sagmb.paper_assets import bibliography as B

MASTER = r"""% Master list: Input by main.tex and supplement.tex.
\providecommand{\doi}[1]{doi:#1}

\begin{thebibliography}{99}

% No DOI; checked by hand.
\bibitem[Bell and McCaffrey(2002)]{bell2002}
Bell, R.~M. and McCaffrey, D.~F. (2002).
\newblock Bias reduction.

\bibitem[Holm(1979)]{holm1979}
Holm, S. (1979).
\newblock A simple sequentially rejective multiple test procedure.

% A first comment line.
% A second comment line.
\bibitem[{Milo et~al.}(2002)]{milo2002}
Milo, R. et~al. (2002).
\newblock Network motifs \TODO{pages}.

% \bibitem[Old(1990)]{old1990}
% Old, A. (1990).

\bibitem[Data(2026)]{data_x}
[data] A data set described by \citet{holm1979} (\citealp{milo2002}).
% \citep{old1990} in a comment

\end{thebibliography}

% Entries not used by this paper:
% \bibitem[Unused(2000)]{unused2000}
"""

MAIN = r"""\documentclass{article}
\begin{document}
As in \citet{holm1979} and \citep[see][p.~3]{milo2002, bell2002}.
% \citep{old1990} is a comment
\input{sec_a}
\input{references_main}
\end{document}
"""

SUPP = r"""\documentclass{article}
\begin{document}
See \citealp{bell2002}.
\input{references}
\end{document}
"""


@pytest.fixture
def paper(tmp_path):
    p = tmp_path / "paper"
    p.mkdir()
    (p / "references.tex").write_text(MASTER)
    (p / "main.tex").write_text(MAIN)
    (p / "sec_a.tex").write_text("Also \\cite{holm1979}.\n")
    (p / "supplement.tex").write_text(SUPP)
    return p


def kinds(probs) -> list[tuple[str, str]]:
    return sorted((p.kind, p.file) for p in probs)


def test_parse_keeps_attached_comments():
    bib = B.parse(MASTER)
    assert [e.key for e in bib.entries] == ["bell2002", "holm1979", "milo2002", "data_x"]
    assert bib.preamble == [r"\providecommand{\doi}[1]{doi:#1}"] and bib.begin == r"\begin{thebibliography}{99}"
    bell, holm, milo, data = bib.entries
    assert B.entry_citations(data) == ["holm1979", "milo2002"]
    assert "old1990" not in data.text                         # a comment below the last line is not the entry's
    assert bell.text.startswith("% No DOI; checked by hand.\n\\bibitem") and bell.text.endswith("Bias reduction.")
    assert holm.text.startswith("\\bibitem[Holm(1979)]")
    assert milo.text.startswith("% A first comment line.\n% A second") and "old1990" not in milo.text
    assert MASTER.split("\n")[milo.line - 1].startswith("\\bibitem[{Milo")
    assert B.parse("no bibliography here") is None


def test_citations_over_inputs(paper):
    cites = B.citations(paper, "main.tex")
    assert [(k, f) for k, f, _ in cites] == [("holm1979", "main.tex"), ("milo2002", "main.tex"),
                                             ("bell2002", "main.tex"), ("holm1979", "sec_a.tex")]
    assert B.reference_inputs(paper, "main.tex") == ["references_main.tex"]
    assert B.reference_inputs(paper, "supplement.tex") == ["references.tex"]


def test_render_lists_only_cited_entries_in_master_order():
    text = B.render(MASTER, {"milo2002", "bell2002", "notthere"}, "main.tex")
    assert text.startswith(B.MARKER) and B.is_generated(text)
    assert text.index("{bell2002}") < text.index("{milo2002}") and "holm1979" not in text
    assert "% A first comment line.\n% A second comment line.\n\\bibitem[{Milo" in text
    assert "unused2000" not in text and "old1990" not in text and "Input by main.tex" not in text
    assert text.rstrip().endswith("\\end{thebibliography}") and "\\providecommand{\\doi}" in text
    empty = B.render(MASTER, set(), "supplement.tex")
    assert "thebibliography" not in empty and "cites no entry" in empty


def test_rules_on_a_paper(paper):
    probs = B.problems(paper)
    # master: one placeholder; supplement prints the master but cites only bell2002; main's list is missing
    assert kinds(probs) == [("citation-undefined", "main.tex"), ("citation-undefined", "main.tex"),
                            ("citation-undefined", "main.tex"), ("placeholder", "references.tex"),
                            ("references-stale", "references_main.tex"), ("uncited-reference", "references.tex"),
                            ("uncited-reference", "references.tex"), ("uncited-reference", "references.tex")]
    uncited = sorted(p.message.split("}")[0] for p in probs if p.kind == "uncited-reference")
    assert uncited == ["\\bibitem{data_x", "\\bibitem{holm1979", "\\bibitem{milo2002"]
    assert B.build(paper, verbose=False) == 0
    gen = (paper / "references_main.tex").read_text()
    assert gen.count("\\bibitem") == 3
    # the placeholder of the copied milo2002 entry is reported once, in the master
    assert kinds(B.problems(paper)) == [("placeholder", "references.tex"), ("uncited-reference", "references.tex"),
                                        ("uncited-reference", "references.tex"), ("uncited-reference", "references.tex")]


def test_entries_citing_entries(paper):
    (paper / "supplement.tex").write_text(SUPP.replace("\\citealp{bell2002}", "\\citealp{data_x}").replace(
        "\\input{references}", "\\input{references_supplement}"))
    assert B.closure(B.parse(MASTER).entries, ["data_x"]) == {"data_x", "holm1979", "milo2002"}
    assert B.build(paper, verbose=False) == 0
    supp = (paper / "references_supplement.tex").read_text()
    assert [ln for ln in supp.split("\n") if ln.startswith("\\bibitem")] == [
        "\\bibitem[Holm(1979)]{holm1979}", "\\bibitem[{Milo et~al.}(2002)]{milo2002}", "\\bibitem[Data(2026)]{data_x}"]
    assert [p.kind for p in B.problems(paper)] == ["placeholder"]
    # an entry citing a key that no entry has is reported at the entry
    master = MASTER.replace("(\\citealp{milo2002})", "(\\citealp{milo2002, gone1999})")
    (paper / "references.tex").write_text(master)
    B.build(paper, verbose=False)
    (prob,) = [p for p in B.problems(paper) if p.kind == "citation-undefined"]
    assert prob.file == "references_supplement.tex" and "gone1999" in prob.message


def test_nocite_star_and_supplement_list(paper):
    (paper / "supplement.tex").write_text(SUPP.replace("\\input{references}", "\\input{references_supplement}"))
    assert B.build(paper, verbose=False) == 0
    supp = (paper / "references_supplement.tex").read_text()
    assert supp.count("\\bibitem") == 1 and "{bell2002}" in supp
    assert [p.kind for p in B.problems(paper)] == ["placeholder"]
    (paper / "supplement.tex").write_text(SUPP.replace("See", "\\nocite{*} See"))
    assert "uncited-reference" not in {p.kind for p in B.problems(paper)}


def test_build_check_detects_a_stale_list(paper, capsys):
    assert B.build(paper, check_only=True, verbose=False) == 1          # not written yet
    assert not (paper / "references_main.tex").exists()
    assert B.build(paper, verbose=False) == 0 and B.build(paper, check_only=True, verbose=False) == 0
    (paper / "sec_a.tex").write_text("Also \\cite{holm1979}; dropped the others.\n")
    (paper / "main.tex").write_text(MAIN.replace(" and \\citep[see][p.~3]{milo2002, bell2002}", ""))
    assert B.build(paper, check_only=True) == 1
    assert "not current" in capsys.readouterr().out
    stale = sorted(p.kind for p in B.problems(paper) if p.file == "references_main.tex")
    assert stale == ["references-stale", "uncited-reference", "uncited-reference"]   # the stale list prints them
    assert B.build(paper, verbose=False) == 0
    assert (paper / "references_main.tex").read_text().count("\\bibitem") == 1


def test_no_master_is_not_an_error(tmp_path):
    (tmp_path / "main.tex").write_text(MAIN)
    assert B.build(tmp_path, verbose=False) == 0


def test_committed_reference_list():
    master = Path(common.PAPER) / B.MASTER
    if not master.exists():
        pytest.skip("no paper/sagmb/references.tex")
    bib = B.parse(master.read_text())
    assert bib is not None and len(bib.entries) == len({e.key for e in bib.entries})       # keys unique
    probs = B.problems(Path(common.PAPER))
    assert [str(p) for p in probs if p.kind == "citation-undefined"] == []
