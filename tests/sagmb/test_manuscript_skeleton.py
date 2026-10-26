"""Checks of the SAGMB manuscript sources in ``paper/sagmb``.

Title page, running title, keywords, abstract length, black links and PDF metadata (SAGMB Instructions for
Authors); the declaration sections in the names and order of the SAGMB Ethical and Legal Declarations template
(with the optional Software availability statement); the wording of the AI statements (De Gruyter AI policy)
and of the data availability statement (two forms of the De Gruyter Data Sharing Policy); appendices before the
references; no literal numbers in ``sec_*.tex``; every citation key defined in ``references.tex``; ISO 4
journal abbreviations; the versions, access dates and URLs of the ``[data]`` entries against the inputs manifest
(``data/sagmb/inputs/inputs_manifest.json``, in git); the CELLxGENE dataset versions against the
``uns/citation`` field of the local h5ad files (marked ``data``).  The cover letter is gitignored: the committed
check is only that it stays gitignored; its disclosures are checked (marked ``data``) when the letter and the
private plan outside the repository are present, with the expected items read from that plan.  The
literal-number scanner is a reduced version of the checker of subproject 24
(``src/r2/paper_assets/prose_numbers.py``); ``sagmb.paper_assets.checker`` is the full checker.

Run::

    cd repo && python -m pytest -q tests/sagmb/test_manuscript_skeleton.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import unquote

import pytest

from sagmb import common

PAPER = common.PAPER
TITLE = "Null models and dependence in beyond-pairwise evaluation of single-cell co-expression networks"
RUNNING_TITLE = "Null models for single-cell co-expression networks"
AFFILIATION = r"Department of Computer Science, University of T\"ubingen, Sand 14, 72076 T\"ubingen, Germany"
EMAIL = "kenduhov.ig@gmail.com"
ORCID = "https://orcid.org/0000-0001-5342-1499"
REPO_URL = "https://github.com/Biodyn-AI/beyond-pairwise"
KEYWORDS = ["single-cell RNA sequencing", "differential co-expression", "pseudoreplication", "pseudotime",
            "null models", "network motifs"]
SECTIONS = ["sec_intro", "sec_data", "sec_methods", "sec_simulation", "sec_application", "sec_discussion",
            "sec_conclusion"]
SEC_FILES = ["sec_abstract", *SECTIONS]
# SAGMB Template for Ethical and Legal Declarations: mandatory statements, in this order, then optional ones
DECLARATIONS = ["Acknowledgments", "Research ethics", "Informed consent", "Author contributions",
                "Use of Large Language Models, AI and Machine Learning Tools", "Conflict of interest",
                "Research funding", "Data availability"]
OPTIONAL_DECLARATIONS = ["Software availability"]
LLM = "Use of Large Language Models, AI and Machine Learning Tools"
# De Gruyter Data Sharing Policy, template forms (fixed parts)
DAS_PUBLIC_DOMAIN = ("The data that support the findings of this study are available in Zenodo at",
                     "These data were derived from the following resources available in the public domain:")
DAS_THIRD_PARTY = ("Restrictions apply to the availability of these data, which were used under license for this "
                   "study", "with the permission of the respective providers")
TS_FILES = {"immune": "data_ts_immune", "lung": "data_ts_lung", "kidney": "data_ts_kidney"}
# [data] entry -> key of the inputs manifest (references section)
MANIFEST_KEYS = {"data_collectri": "collectri", "data_dorothea": "dorothea", "data_trrust": "trrust",
                 "data_humantfs": "lambert", "data_hgnc": "hgnc"}
FILE_NAMED = {"trrust", "hgnc"}         # entries that name the analysed file (the others are local exports)
# dates printed in a [data] entry that are not in the manifest: HTTP Last-Modified headers read on 2026-10-26
EXTRA_DATES = {"data_humantfs": {"2019-09-05"}}
TS_SUPERSEDED = "superseded in the collection on 2026-06-11"
DEPOSIT_KEYS = ["data_release", "data_support"]          # the paper's own Zenodo deposit (DOI at submission)
NO_DOI = {"bell2002", "holm1979"}   # no DOI registered (see the comments in references.tex)
# References the plan names explicitly (planning/SAGMB_REFRAME_PLAN.md and the task of stage S0)
REQUIRED_KEYS = ["zimmerman2021", "squair2021", "pustejovsky2018", "tipton2015", "theiler1992", "artzy2004",
                 "lambert2018", "mullerdott2023", "garcia2019", "kim2024", "su2023", "specht2017",
                 "phipson2010", "bradley1978", "fieller1957", "benjamini1995", "heller2009", "owen2007",
                 "spearman1904", "schuirmann1987", "milo2002", "tabula2022", "ts2024", "schreiber1996",
                 "cheneby2018", "data_ts_immune", "data_ts_lung", "data_ts_kidney", "data_collectri",
                 "data_dorothea", "data_trrust", "data_humantfs", "data_hgnc", *DEPOSIT_KEYS]
FULL_JOURNAL_NAMES = ["Nature Methods", "Nature Biotechnology", "Nature Communications", "Nature Genetics",
                      "Nature Reviews", "Genome Research", "Genome Biology", "Nucleic Acids Research",
                      "Proceedings of the National Academy", "Journal of the", "Statistical Applications",
                      "BMC Bioinformatics", "Cell Systems", "Cell Reports", "Molecular Systems Biology",
                      "Annals of", "Physical Review"]
# abbreviations that are not ISO 4 (LTWA): the ISO 4 form is in the comment
NON_ISO4 = ["BMC Bioinf.",           # BMC Bioinform.
            "BMC Genomics",          # BMC Genom.
            "J. Roy. Stat. Soc.",    # J. R. Stat. Soc. (Ser. B)
            "Stat. Soc. B ",         # J. R. Stat. Soc. Ser. B
            "Sci. USA"]              # Proc. Natl. Acad. Sci. U.S.A.
# private sources of the cover-letter disclosures (outside the repository, never committed)
PLAN = common.SP / "planning" / "SAGMB_REFRAME_PLAN.md"
BOARD = common.SP / "planning" / "sagmb_design_20261026" / "editorial_board.txt"
DISCLOSURE_RE = re.compile(r"SAGMB\.\d{4}\.\d{4}|PONE-D-\d{2}-\d{5}|\b\d{4}\.\d{5}\b|BMC Genomics \d+:\s*\d+")

CITE_RE = re.compile(r"\\(?:cite|citet|citep|citealp|citealt|citeauthor|citeyear|citeyearpar|nocite)\*?"
                     r"(?:\[[^\]]*\]){0,2}\{([^}]*)\}")
BIBITEM_RE = re.compile(r"\\bibitem(?:\[(?:[^\[\]]|\[[^\]]*\])*\])?\{([^}]+)\}")
NUM_RE = re.compile(r"(?<![A-Za-z_^\\\d.])(\d+(?:\{,\}\d{3})*(?:\.\d+)?)")
DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
ARG_CMDS = ("label", "ref", "cref", "Cref", "eqref", "cite", "citet", "citep", "citealp", "citeauthor", "citeyear",
            "input", "include", "url", "nolinkurl", "href", "includegraphics", "begin", "end", "InputIfFileExists")
DISPLAY_ENVS = ("equation", "equation*", "align", "align*", "gather", "gather*", "multline", "multline*")


def _read(name: str) -> str:
    path = PAPER / name
    assert path.exists(), f"missing {path}"
    return path.read_text()


def strip_comments(text: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in text.split("\n"))


def comments(text: str) -> list[str]:
    return [m.group(1) for ln in text.split("\n") if (m := re.search(r"(?<!\\)%(.*)$", ln))]


def _blank(s: str, a: int, b: int) -> str:
    return s[:a] + re.sub(r"[^\n]", " ", s[a:b]) + s[b:]


def mask_args(text: str) -> str:
    """Blank the (balanced-brace) arguments of reference, citation and structure commands."""
    pat = re.compile(r"\\(" + "|".join(ARG_CMDS) + r")\*?(\[[^\]]*\])?\{")
    pos = 0
    while (m := pat.search(text, pos)):
        depth, i = 1, m.end()
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        text = _blank(text, m.start(), i)
        pos = i
    return text


def mask_display(text: str) -> str:
    for env in DISPLAY_ENVS:
        rx = re.compile(r"\\begin\{" + re.escape(env) + r"\}.*?\\end\{" + re.escape(env) + r"\}", re.S)
        text = rx.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), text)
    return re.sub(r"\\\[.*?\\\]", lambda m: re.sub(r"[^\n]", " ", m.group(0)), text, flags=re.S)


def _math_spans(line: str) -> list[tuple[int, int]]:
    spans, i, start = [], 0, None
    while i < len(line):
        if line[i] == "\\":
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


def literal_numbers(text: str) -> list[str]:
    """Literal numbers in LaTeX prose (comments removed; command arguments and display math masked).

    Allowed: digits glued to letters (identifiers such as CR2), integers 0-3 inside a longer inline-math
    expression (equation constants) and four-digit years after an author name, "et al." or "(".
    """
    found = []
    for ln in mask_args(mask_display(strip_comments(text))).split("\n"):
        spans = _math_spans(ln)
        work = re.sub(r"\\[A-Za-z]+", lambda m: " " * len(m.group(0)), ln)
        for m in NUM_RE.finditer(work):
            lit, pos = m.group(1), m.start(1)
            span = next(((a, b) for a, b in spans if a < pos < b), None)
            if span is not None and re.fullmatch(r"[0-3]", lit):
                body = re.sub(r"[\s{}]|\\[,;!]", "", work[span[0] + 1:span[1] - 1])
                if body != lit:
                    continue
            if span is None and re.fullmatch(r"(19|20)\d\d", lit) and re.search(
                    r"(?:\bet(?:~|\s)+al\.|\b[A-Z][A-Za-z\-]+|\()(?:~|\s)*$", work[:pos]):
                continue
            found.append(f"{lit!r} in: {ln.strip()[:100]}")
    return found


def comment_numbers(text: str) -> list[str]:
    """Literal numbers in comments: planning-stage counts must not sit in the section files."""
    return [f"{m.group(1)!r} in: %{c.strip()[:100]}" for c in comments(text) for m in NUM_RE.finditer(c)]


def bibitem_keys() -> list[str]:
    return BIBITEM_RE.findall(strip_comments(_read("references.tex")))


def cite_keys(text: str) -> set[str]:
    return {k.strip() for grp in CITE_RE.findall(strip_comments(text)) for k in grp.split(",") if k.strip()}


def bibitem_bodies() -> dict[str, str]:
    text = strip_comments(_read("references.tex"))
    text = text[:text.index(r"\end{thebibliography}")]
    parts = re.split(r"(?=\\bibitem)", text)
    out = {}
    for p in parts:
        m = BIBITEM_RE.match(p)
        if m:
            out[m.group(1)] = p[m.end():]
    return out


def section_text(main: str, name: str) -> str:
    """Body of the unnumbered section ``name`` of main.tex (up to the next section or appendix)."""
    body = strip_comments(main)
    start = body.index("\\section*{" + name + "}") + len("\\section*{" + name + "}")
    end = min(i for i in (body.find("\\section", start), body.find("\\appendix", start)) if i >= 0)
    return body[start:end]


def flat(text: str) -> str:
    """One-line text with LaTeX underscore escapes undone (file names in ``\\texttt``)."""
    return " ".join(text.split()).replace("\\_", "_")


def without_todo(text: str) -> str:
    """``text`` with every ``\\TODO{...}`` (balanced braces) removed."""
    out, i = [], 0
    while (j := text.find("\\TODO{", i)) >= 0:
        out.append(text[i:j])
        depth, k = 1, j + len("\\TODO{")
        while k < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[k], 0)
            k += 1
        i = k
    return "".join(out) + text[i:]


def manifest() -> dict:
    return json.loads(common.INPUTS_MANIFEST.read_text())


def creators(body: str) -> str:
    """The creator part of a ``[data]`` entry (between the marker and the year)."""
    return re.match(r"\s*\[data\]\s*(.*?)\(\d{4}[a-z]?\)", body, re.S).group(1)


# ---------------------------------------------------------------------------------------------------
# Scanner self-tests (the checks below are only as good as the scanner)
# ---------------------------------------------------------------------------------------------------
def test_literal_number_scanner_on_examples():
    assert literal_numbers("we kept 500 cells per block")
    assert literal_numbers("a rate of 0.05 was used")
    assert literal_numbers(r"the margin $0.1$ on the z scale")
    assert literal_numbers(r"$3$ lineages")
    assert not literal_numbers(r"see Section~\ref{sec:s2} and \citet{zimmerman2021}")
    assert not literal_numbers(r"the CR2 test and $x^2 + 1$")
    assert not literal_numbers("as in Zimmerman et al. 2021")
    assert not literal_numbers("% 500 cells (a comment)")
    assert not literal_numbers("\\begin{equation}\n v = 1.06/(n-3)\n\\end{equation}")
    assert comment_numbers("text % 500 cells")
    assert not comment_numbers("text % the CR2 test")


# ---------------------------------------------------------------------------------------------------
# Title page and front matter
# ---------------------------------------------------------------------------------------------------
def test_house_layout():
    main = strip_comments(_read("main.tex"))
    assert re.search(r"\\documentclass\[11pt,a4paper\]\{article\}", main)
    for pkg in (r"\\usepackage\[T1\]\{fontenc\}", r"\\usepackage\{mathptmx\}",
                r"\\usepackage\[margin=2\.5cm\]\{geometry\}", r"\\usepackage\[authoryear,round\]\{natbib\}",
                r"\\usepackage\{lineno\}", r"\\usepackage\{hyperref\}"):
        assert re.search(pkg, main), pkg
    assert "\\linenumbers" in main
    assert "\\InputIfFileExists{numbers.tex}" in main
    # numbered pages with the title page as page 1
    assert "\\pagenumbering{arabic}" in main
    assert not re.search(r"\\thispagestyle\{empty\}|\\pagestyle\{empty\}|\\setcounter\{page\}", main)
    assert "\\nocite{*}" not in main


@pytest.mark.parametrize("name", ["main.tex", "supplement.tex"])
def test_black_links_and_pdf_metadata(name):
    """SAGMB: black main text, so no coloured links; PDF title, author and language set (accessibility)."""
    text = strip_comments(_read(name))
    setup = text[text.index("\\hypersetup{"):]
    setup = setup[:setup.index("}}") + 2]
    assert re.match(r"\\hypersetup\{hidelinks\b", setup)
    assert "colorlinks" not in text
    title = re.search(r"pdftitle=\{([^}]*)\}", setup).group(1)
    assert title.endswith(TITLE)
    assert re.search(r"pdfauthor=\{Ihor Kendiukhov\}", setup)
    assert re.search(r"pdflang=\{en\}", setup)


def test_title_page_elements():
    main = strip_comments(_read("main.tex"))
    title = re.search(r"\\title\{(.*?)\}\n", main, re.S).group(1)
    assert " ".join(title.split()) == TITLE
    author = main[main.index("\\author{"):main.index("\\date{")]
    assert "Ihor Kendiukhov\\textsuperscript{*}" in author
    assert AFFILIATION in author
    assert EMAIL in author and ORCID in author
    corr = re.search(r"\\textsuperscript\{\*\}Corresponding author:(.*?)\n", main).group(1)
    assert AFFILIATION in corr and EMAIL in corr
    # front matter comes before the first section
    first = main.index("\\input{sec_intro}")
    assert main.index("\\maketitle") < main.index("Running title") < main.index("\\begin{abstract}") < first


def test_running_title():
    main = strip_comments(_read("main.tex"))
    m = re.search(r"\\textbf\{Running title:\}\s*(.+?)\s*$", main, re.M)
    assert m, "the running head must be labelled 'Running title'"
    assert m.group(1) == RUNNING_TITLE
    assert len(m.group(1)) <= 75


def test_keywords():
    main = strip_comments(_read("main.tex"))
    m = re.search(r"\\textbf\{Keywords:\}\s*(.+?)\s*$", main, re.M)
    kws = [k.strip() for k in m.group(1).split(";")]
    assert 3 <= len(kws) <= 6
    assert kws == KEYWORDS
    assert main.index("\\end{abstract}") < m.start() < main.index("\\input{sec_intro}")


def test_abstract_is_placeholder_under_word_limit():
    main = strip_comments(_read("main.tex"))
    assert re.search(r"\\begin\{abstract\}\s*\\input\{sec_abstract\}\s*\\end\{abstract\}", main)
    text = strip_comments(_read("sec_abstract.tex"))
    words = re.sub(r"\\[A-Za-z]+\*?|[{}~]", " ", text).split()
    assert len(words) < 200
    fixed = re.sub(r"\\TODO\{[^}]*\}", " ", text)
    assert len(re.sub(r"\\[A-Za-z]+\*?|[{}~]", " ", fixed).split()) <= 115   # plan: fixed text <= 115 words
    assert "\\TODO{" in text                        # result slots are still placeholders


def test_sections_are_input_in_order():
    main = strip_comments(_read("main.tex"))
    pos = [main.index("\\input{" + s + "}") for s in SECTIONS]
    assert pos == sorted(pos)
    for s in SEC_FILES:
        assert (PAPER / f"{s}.tex").exists()
    assert _read("sec_intro.tex").lstrip().startswith("\\section{Introduction}")


# ---------------------------------------------------------------------------------------------------
# Declarations, appendices, references
# ---------------------------------------------------------------------------------------------------
def test_declarations_in_template_order():
    main = strip_comments(_read("main.tex"))
    tail = main[main.index("\\input{sec_conclusion}"):main.index("\\appendix")]
    found = re.findall(r"\\section\*\{([^}]*)\}", tail)
    assert found[:len(DECLARATIONS)] == DECLARATIONS
    assert found[len(DECLARATIONS):] == [s for s in OPTIONAL_DECLARATIONS if s in found]
    assert section_text(main, "Research ethics").strip() == "Not applicable."
    assert section_text(main, "Informed consent").strip() == "Not applicable."
    assert section_text(main, "Author contributions").strip() == (
        "The author has accepted responsibility for the entire content of this manuscript and approved its "
        "submission.")
    assert section_text(main, "Conflict of interest").strip() == "The author states no conflict of interest."
    assert section_text(main, "Research funding").strip() == "None declared."


def test_ai_statements_are_complete():
    """De Gruyter AI policy: AI use in study design in the Acknowledgments; tool, models and purpose in the LLM
    statement; nothing that over-claims the author's or the checker's role."""
    main = _read("main.tex")
    ack = flat(section_text(main, "Acknowledgments"))
    assert "Claude Code" in ack and "study design" in ack and "analysis plan" in ack
    assert "multi-agent workflows" in ack
    # the author's decisions and the agents' implementation choices, as recorded in the decision log
    assert "approved the analysis plan and the decisions recorded as author decisions" in ack
    assert "decision log" in ack and "module-design rows" in ack
    assert "every analytical decision" not in ack
    llm = flat(section_text(main, LLM))
    assert "Claude Code (Anthropic)" in llm
    assert re.search(r"model Claude \w+ [\d.]+ from \d{4}-\d{2}-\d{2}", llm), "model and period of use"
    for phrase in ("wrote the analysis and plotting code and its tests", "ran the analysis pipeline",
                   "drafted and edited the manuscript text",
                   "wrote the scripts that generate the reported results from the analysis tables",
                   "AI-written plotting and table code",
                   "no data, figure or image was generated, altered or enhanced by a generative AI model"):
        assert phrase in llm, phrase
    # over-claims of the earlier draft
    for phrase in ("every number in the text", "author's plotting scripts", "to check every reported number",
                   "All analyses were run by scripts"):
        assert phrase not in llm, phrase
    # the author's own role is stated only once the author has confirmed it
    assert "The author reviewed" not in without_todo(llm)
    assert "\\TODO{the author's own role" in llm


def test_appendices_before_references():
    main = strip_comments(_read("main.tex"))
    i_app = main.index("\\appendix")
    i_proofs = main.index("\\section{Proofs}")
    i_symbols = main.index("\\section{Symbols}")
    i_refs = main.index("\\input{references_main}")
    assert main.index("\\section*{Data availability}") < i_app < i_proofs < i_symbols < i_refs
    assert i_refs < main.index("\\end{document}")


def test_data_availability_uses_template_forms():
    main = _read("main.tex")
    das = flat(section_text(main, "Data availability"))
    for phrase in (*DAS_PUBLIC_DOMAIN, *DAS_THIRD_PARTY):
        assert phrase in das, phrase
    # the deposit (Zenodo DOI and record number filled in at submission) and its [data] entries
    assert re.search(r"Zenodo at \\TODO\{DOI", das)
    for key in DEPOSIT_KEYS:
        assert key in cite_keys(das), key
    assert f"https://cellxgene.cziscience.com/collections/{common.CELLXGENE_COLLECTION}" in das
    for key in [*TS_FILES.values(), *MANIFEST_KEYS]:
        assert key in cite_keys(das), key
    # what can and cannot be re-obtained
    assert "license=academic" in das
    assert "data/sagmb/inputs/inputs_manifest.json" in das and "SHA-256" in das
    # "every input by its ... SHA-256 checksum" holds only while the manifest has a hash for each input
    m = manifest()
    unhashed = [k for k, e in m["references"].items() if not e.get("sha256")]
    unhashed += [k for k in TS_FILES if not m["h5ad"][k].get("sha256")]
    assert ("\\TODO{SHA-256" in das) == bool(unhashed), f"inputs without SHA-256 in the manifest: {unhashed}"
    assert "OmniPath and the HGNC serve only their current release" in das
    assert "download them and verify their checksums" not in das
    assert TS_SUPERSEDED in das
    # the code is in the optional Software availability statement, with a release and the Zenodo DOI
    sw = flat(section_text(main, "Software availability"))
    assert REPO_URL in sw and "MIT licence" in sw
    assert re.search(r"release \\TODO\{release tag and commit", sw)
    assert "data_release" in cite_keys(sw)
    assert REPO_URL not in das and "branch" not in das


def test_dataset_versions_in_das_and_references():
    """Tabula Sapiens dataset versions: the inputs manifest, the DAS and the [data] entries agree."""
    das = section_text(_read("main.tex"), "Data availability")
    bodies = bibitem_bodies()
    h5ad = manifest()["h5ad"]
    for name, key in TS_FILES.items():
        body = flat(bodies[key])
        url = h5ad[name]["dataset_version_url"]
        assert h5ad[name]["collection_id"] == common.CELLXGENE_COLLECTION
        assert url in das and url in body, name
        assert f"dataset version {h5ad[name]['dataset_version_id']}" in body
        assert common.CELLXGENE_COLLECTION in body
        assert TS_SUPERSEDED in body and "no DOI" in body
        assert body.startswith("[data]")


def test_data_entries_match_inputs_manifest():
    """Versions, access dates, query URLs and files of the reference [data] entries come from the manifest."""
    refs = manifest()["references"]
    bodies = bibitem_bodies()
    for key, mkey in MANIFEST_KEYS.items():
        entry, body = refs[mkey], flat(bodies[key])
        assert body.startswith("[data]"), key
        url = re.sub(r"^https?://", "", unquote(entry["url"]))
        assert url in body, f"{key}: query or download URL {url}"
        dates = set(DATE_RE.findall(entry["access_date"]))
        assert dates and all(d in body for d in dates), f"{key}: access dates {sorted(dates)}"
        printed = set(DATE_RE.findall(body))
        assert printed <= dates | EXTRA_DATES.get(key, set()), f"{key}: dates not in the manifest {printed - dates}"
        if mkey in FILE_NAMED:
            assert entry["file"] in body, f"{key}: file {entry['file']}"
        for src in (entry.get("upstream_raw", {}).get("obtained", ""), entry.get("obtained", "")):
            for tool in re.findall(r"omnipath-server [\d.]*\d|omnipath Python client [\d.]*\d", src):
                assert tool in body, f"{key}: {tool}"
        if version := re.search(r"v_(\d+\.\d+)", entry["url"]):
            assert f"version {version.group(1)}" in body, key
        if "license=academic" in entry["url"]:
            assert "OmniPath serves only its current release" in body, key
            assert "OmniPath" not in creators(bodies[key]), f"{key}: OmniPath is the repository, not the creator"
        assert "no DOI" in body, f"{key}: say that no DOI exists"
    for key in DEPOSIT_KEYS:
        body = flat(bodies[key])
        assert body.startswith("[data] Kendiukhov, I.") and "Zenodo" in body and "\\TODO{DOI}" in body


@pytest.mark.data
def test_dataset_versions_match_h5ad_citation():
    h5py = pytest.importorskip("h5py")
    main = _read("main.tex")
    bodies = bibitem_bodies()
    for name, key in TS_FILES.items():
        path = common.TS_H5AD[name]
        if not path.exists():
            pytest.skip(f"missing {path}")
        with h5py.File(path, "r") as f:                 # reads only uns, never X
            cit = f["uns"]["citation"][()]
        cit = cit.decode() if isinstance(cit, bytes) else str(cit)
        version = re.search(r"Dataset Version: (https://datasets\.cellxgene\.cziscience\.com/[0-9a-f-]+\.h5ad)",
                            cit).group(1)
        collection = re.search(r"Collection: https://cellxgene\.cziscience\.com/collections/([0-9a-f-]+)", cit).group(1)
        assert collection == common.CELLXGENE_COLLECTION
        assert version in section_text(main, "Data availability"), name
        assert version in bodies[key], name
        assert common.TS_PUBLICATION_DOI in cit


def test_every_citation_key_is_defined():
    keys = bibitem_keys()
    assert len(keys) == len(set(keys)), "duplicate \\bibitem keys"
    defined = set(keys)
    used = set()
    for name in ["main.tex", "supplement.tex", "references.tex", *[f"{s}.tex" for s in SEC_FILES]]:
        used |= cite_keys(_read(name))
    assert used, "no citation found"
    assert not used - defined, f"undefined citation keys: {sorted(used - defined)}"


def test_reference_list_format():
    bodies = bibitem_bodies()
    for key in REQUIRED_KEYS:
        assert key in bodies, key
    for key, body in bodies.items():
        flat_body = " ".join(body.split())
        if key.startswith("data_"):
            assert flat_body.startswith("[data]"), key
            assert re.match(r"\[data\] .+? \(\d{4}[a-z]?\)\.", flat_body), f"{key}: creator and year"
            continue
        assert re.search(r"\(\d{4}[a-z]?\)\.", flat_body), f"{key}: year"
        if key not in NO_DOI:
            assert "\\doi{10." in flat_body, f"{key}: DOI"
        jrnl = flat_body.split("\\newblock")[-1] if "\\newblock" in flat_body else flat_body
        for full in FULL_JOURNAL_NAMES:            # titles may contain these words; journals must not
            assert full not in jrnl, f"{key}: unabbreviated journal name {full!r}"
        for abbr in NON_ISO4:
            assert abbr not in jrnl, f"{key}: {abbr!r} is not the ISO 4 abbreviation"
    # retired entries of the earlier list stay commented out
    text = _read("references.tex")
    tail = text[text.index(r"\end{thebibliography}"):]
    assert all(ln.startswith("%") or not ln.strip() for ln in tail.split("\n")[1:])
    assert "% \\bibitem[Cui et~al.(2024)]{cui2024}" in tail


def test_natbib_labels_are_unique():
    """Two entries with the same author-year label would print the same citation (natbib needs 2018a/2018b)."""
    labels = re.findall(r"\\bibitem\[((?:[^\[\]]|\[[^\]]*\])*)\]\{", strip_comments(_read("references.tex")))
    assert len(labels) == len(set(labels)), sorted({x for x in labels if labels.count(x) > 1})


def test_no_private_manuscript_ids_in_committed_paper_files():
    """The repository is public: ids of the author's other submissions stay in the gitignored cover letter."""
    for name in ["main.tex", "supplement.tex", "references.tex", "README.md", *[f"{s}.tex" for s in SEC_FILES]]:
        assert not re.search(r"SAGMB\.\d{4}\.\d{4}|PONE-D-\d{2}-\d{5}", _read(name)), name
    assert not re.search(r"SAGMB\.\d{4}\.\d{4}|PONE-D-\d{2}-\d{5}", Path(__file__).read_text())


# ---------------------------------------------------------------------------------------------------
# Section files
# ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", SEC_FILES)
def test_no_literal_numbers_in_section_files(name):
    text = _read(f"{name}.tex")
    assert not literal_numbers(text), literal_numbers(text)
    assert not comment_numbers(text), comment_numbers(text)


def test_no_withdrawn_framing_in_paper():
    for name in ["main.tex", "supplement.tex", *[f"{s}.tex" for s in SEC_FILES]]:
        text = strip_comments(_read(name)).lower()
        assert "scgpt" not in text and "foundation model" not in text, name


def test_supplement_skeleton():
    supp = strip_comments(_read("supplement.tex"))
    heads = re.findall(r"\\section\{([^}]*)\}", supp)
    assert len(heads) == 10
    assert "\\renewcommand{\\thesection}{S\\arabic{section}}" in supp
    assert "\\externaldocument[][nocite]{main}" in supp
    assert "\\nocite{*}" not in supp


def test_cover_letter_is_gitignored():
    gitignore = (common.REPO / ".gitignore").read_text().split("\n")
    assert "paper/sagmb/cover_letter.*" in gitignore


def _private_disclosures() -> list[str]:
    """Manuscript and article ids the plan (outside the repository) says the cover letter must disclose."""
    m = re.search(r"\*\*Cover letter\*\* discloses:\n((?:- .*\n?)+)", PLAN.read_text())
    assert m, f"no 'Cover letter discloses' list in {PLAN}"
    return DISCLOSURE_RE.findall(m.group(1))


@pytest.mark.data
def test_cover_letter_disclosures():
    """Checked only where the private files exist (the letter is gitignored; the plan is outside the repo)."""
    path = PAPER / "cover_letter.tex"
    if not path.exists():
        pytest.skip(f"missing {path} (gitignored)")
    letter = path.read_text()
    body = strip_comments(letter)
    compact = re.sub(r"\s+", "", body)
    if PLAN.exists():
        items = _private_disclosures()
        assert items
        for item in items:
            assert re.sub(r"\s+", "", item) in compact, item
    if BOARD.exists():
        name = re.search(r"Editor-in-Chief\s*\n([^,\n]+)", BOARD.read_text()).group(1).strip()
        assert f"Professor {name}" in body and f"Dear Professor {name.split()[-1]}," in body
    # prior submissions written out (decision-log row g0_prior_submissions), re-confirmed at gate G4
    prior = re.search(r"Prior submissions of the earlier text\.(.*?)\n\n", body, re.S).group(1)
    assert "PLOS ONE" in prior and "rejected" in prior and "was not submitted" in prior
    assert "\\TODO{re-confirm at gate G4" in prior
    # the AI paragraph mirrors the manuscript's statement
    llm = flat(section_text(_read("main.tex"), LLM))
    ai = flat(re.search(r"Use of AI tools\.(.*?)\n\n", body, re.S).group(1))
    for phrase in ("no data, figure or image was generated, altered or enhanced by a generative AI model other "
                   "than by running this code", "module-design rows", "AI-written plotting and table code"):
        assert phrase in llm or phrase in flat(section_text(_read("main.tex"), "Acknowledgments")), phrase
        assert phrase in ai, phrase
    # referees: postal address and e-mail for each; long strings breakable (no \texttt e-mail overflow)
    referees = re.findall(r"\\item (.*)", body.split("Suggested referees")[1])
    assert len(referees) >= 3
    for r in referees:
        assert re.search(r"\\nolinkurl\{[^}]+@[^}]+\}", r), r[:60]
        assert re.search(r"\d", r.split("\\nolinkurl")[0]), f"postal address: {r[:60]}"
    assert not re.search(r"\\texttt\{[^}]*(@|/)", body)
    # the BMC article is not called the published version of the arXiv audit until that is verified
    assert "published version" not in body
