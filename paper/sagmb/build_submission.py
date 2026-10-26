r"""Assemble the SAGMB submission folder ``paper/sagmb/submission/`` and its checklist.

Adapted from subproject 24 ``paper/r2/build_submission.py``.

Usage (from the repository root, after compiling ``main.tex``, ``supplement.tex`` and ``cover_letter.tex`` with
latexmk as in ``paper/sagmb/README.md``)::

    PYTHONPATH=src python paper/sagmb/build_submission.py
    PYTHONPATH=src python paper/sagmb/build_submission.py --skip-compile
    PYTHONPATH=src python paper/sagmb/build_submission.py --no-declarations --figure-format eps
    PYTHONPATH=src python paper/sagmb/build_submission.py --build-dir "$B"

``--build-dir`` is the directory where the documents were compiled: their PDFs, ``.aux``, ``.log`` and ``.fls``
files are read there (default: ``paper/sagmb/`` itself, the in-place build of the README; another directory is,
for example, a temporary copy ``$B`` of ``paper/sagmb/`` compiled there); the sources are always read from
``paper/sagmb/``.  ``--skip-compile`` leaves out the standalone latexmk check of ``latex_source.zip`` (the
checklist then says it was not run; the scan of the zip for comments, draft markers and repository paths runs
anyway); ``--no-declarations`` checks the existing declarations form instead of rebuilding it;
``--figure-format eps`` submits the EPS instead of the TIF of each figure (``both``: both files).

Written into ``paper/sagmb/submission/`` (gitignored):

* ``manuscript.pdf`` (from ``main.pdf``), ``supplement.pdf`` and ``cover_letter.pdf``, from the build directory;
  a PDF older than one of the files its source reads is reported as stale, and so is a PDF compiled in a build
  copy whose sources differ from those in ``paper/sagmb/``;
* ``SAGMB_Ethical_and_Legal_Declarations.docx`` and ``.txt``, rebuilt from ``main.tex`` by
  ``build_declarations.py`` and checked (with open ``\TODO`` markers a draft form is written and the check fails,
  listing every marker);
* ``figures/``: the main figures as separate files from ``paper/sagmb/figures/``: for each graphic that
  ``main.tex`` (with its inputs) includes, in order of inclusion, the TIF or EPS file of the same stem (one file
  per figure, the TIF unless ``--figure-format`` says otherwise); a main graphic without such a file is missing,
  and a TIF/EPS file that neither ``main.tex`` nor ``supplement.tex`` includes is a failed check (a stray file is
  never submitted); the files of supplementary figures stay out (they are inside ``supplement.pdf``).
  Resolution (>= 300 dpi), TIFF compression (LZW) and the EPS header are checked; ``alt_text.csv`` holds the alt
  text of each file, from its sidecar (``ALT_SIDECARS``, e.g. ``fig1_alt.txt`` as the figure module writes it,
  or a row of ``figures/alt_text.csv``), checked against the De Gruyter length of 100-150 characters;
* ``latex_source.zip``: exactly the files needed to compile ``main.tex`` and ``supplement.tex`` standalone, found
  by following ``\input``, ``\include``, ``\InputIfFileExists``, ``\includegraphics``, ``\bibliography`` and local
  classes and packages from both documents, plus the INPUT lines of their ``.fls`` recorder files when these are
  current; full-line ``%`` comments (provenance notes, repository paths) are removed from the TeX-syntax files
  (``.tex``, ``.sty``, ``.cls``, ``.bst``).  Every text member of the zip (all but images, PDFs and archives,
  README_LATEX.txt included) is scanned for draft markers and repository paths, and the TeX-syntax members for
  full-line comments, whether or not the zip is compiled.  The compile check unzips it into an empty temporary
  directory and compiles there with latexmk (supplement, main, supplement, main, because the documents
  cross-reference each other through xr): exit codes, errors, undefined references and citations, and whether
  the text equals that of the PDFs in the build directory;
* ``SUBMISSION_CHECKLIST.md``: the files with pages, size and SHA-256; the checks (abstract words after macro
  expansion, counted by ``sagmb.paper_assets.checker`` when it is there and by the plain-text rendering of
  ``build_declarations.py`` otherwise; figures; the zip scan; the standalone compile; LaTeX warnings of the
  compiled documents); missing inputs and failed checks; the open items for the author.

A missing input (no PDFs yet, no figures, no template) is reported in the checklist, never a crash.  The exit code
is 0 only when every check passes.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from sagmb import common  # noqa: E402

HERE = Path(__file__).resolve().parent


def _load_declarations():
    """``build_declarations.py`` of this directory, imported once (it is a script, not a package module)."""
    name = "sagmb_build_declarations"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / "build_declarations.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


decl = _load_declarations()

ABSTRACT_MAX_WORDS = 200
ALT_MIN, ALT_MAX = 100, 150                    # De Gruyter accessible-manuscript guide (v6, 2026-03-31)
MIN_DPI = 300
FIGURE_EXT = (".tif", ".tiff", ".eps")
GRAPHICS_EXT = (".pdf", ".png", ".jpg", ".jpeg", ".mps", ".eps", ".tif", ".tiff")
ALT_SIDECARS = ("{stem}.alt.txt", "{name}.alt.txt", "{stem}_alt.txt", "{stem}.alt", "{stem}_alt_text.txt",
                "{stem}.alt_text.txt", "{stem}.alttext.txt", "{stem}.alt.json", "{stem}.json")
GENERATED_EXT = {".aux", ".bbl", ".blg", ".fls", ".fdb_latexmk", ".log", ".out", ".toc", ".lof", ".lot", ".nav",
                 ".snm", ".vrb", ".bcf", ".xdv", ".dvi", ".idx", ".ind", ".ilg", ".brf", ".spl", ".synctex"}
# draft markers and repository paths that must not reach the journal's copy of the sources
ARTEFACT_RE = re.compile(r"/Users/|biodyn-work|subproject_|paper/sagmb|planning/|\bTODO\b|\bFIXME\b|\bXXX\b|FINALIZE")
# a definition of the \TODO macro (name and body) is not a marker: the preamble may keep it once every marker
# is resolved
TODO_DEF_RE = re.compile(r"\\(?:newcommand|renewcommand|providecommand|DeclareRobustCommand)\*?\s*\{?\s*"
                         r"\\(?:TODO|todo)(?![A-Za-z@])\s*\}?(?:\s*\[\d\])?(?:\s*\[[^\]]*\])?\s*(?=\{)")
TEX_SYNTAX_EXT = (".tex", ".sty", ".cls", ".bst")      # full-line % comments removed by build_zip, and checked
BINARY_EXT = (".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".gif", ".gz", ".zip")   # not scanned as text
ZIP_DATE = (2026, 10, 26, 0, 0, 0)            # fixed member dates: the same sources give the same zip
ORCID = "0000-0001-5342-1499"
SCHOLARONE = "https://mc.manuscriptcentral.com/dgsagmb"
REFEREE_FILE = "planning/sagmb_design_20261026/literature.md"     # under the subproject root, outside git
PLAN_FILE = "planning/SAGMB_REFRAME_PLAN.md"                       # idem: cover-letter disclosures
CHECKER_LINES = 60                            # checker problems listed in the checklist (the rest counted)


@dataclass(frozen=True)
class Layout:
    """Where the inputs and outputs are; tests point it at temporary directories."""
    paper: Path = common.PAPER
    out: Path = common.PAPER / "submission"
    template: Path = common.PAPER / "declarations" / decl.TEMPLATE_NAME
    template_sha256: str | None = decl.TEMPLATE_SHA256
    main: str = "main"
    supplement: str = "supplement"
    cover: str = "cover_letter"
    build: Path | None = None           # where the documents were compiled (PDF, aux, log, fls); None: ``paper``

    @property
    def build_dir(self) -> Path:
        return Path(self.build) if self.build is not None else self.paper

    @property
    def in_place(self) -> bool:
        return self.build_dir.resolve() == self.paper.resolve()

    @property
    def where(self) -> str:
        """The build directory as the checklist names it."""
        return "paper/sagmb" if self.in_place else str(self.build_dir)

    @property
    def figures(self) -> Path:
        return self.paper / "figures"

    def documents(self) -> list[tuple[str, str, str]]:
        """(name in the submission folder, source stem in paper/, description)."""
        return [("manuscript.pdf", self.main, "Manuscript (complete PDF, the reference file for peer review)"),
                ("supplement.pdf", self.supplement, "Supplementary material"),
                ("cover_letter.pdf", self.cover, "Cover letter")]

    def declarations(self):
        return decl.Layout(paper=self.paper, template=self.template, out_dir=self.out, main=self.main,
                           template_sha256=self.template_sha256, build=self.build)


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------


def _natural(p: Path | str) -> list:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", Path(p).name)]


def _within(p: Path, d: Path) -> bool:
    try:
        Path(p).resolve().relative_to(Path(d).resolve())
        return True
    except ValueError:
        return False


def pdf_pages(p: Path) -> int | None:
    if not shutil.which("pdfinfo"):
        return None
    out = subprocess.run(["pdfinfo", str(p)], capture_output=True, text=True).stdout
    m = re.search(r"^Pages:\s+(\d+)", out, re.M)
    return int(m.group(1)) if m else None


def pdf_text(p: Path) -> str | None:
    if not shutil.which("pdftotext") or not Path(p).is_file():
        return None
    return subprocess.run(["pdftotext", "-nopgbrk", str(p), "-"], capture_output=True, text=True).stdout


def _write_atomic(path: Path, text: str) -> None:
    common.ensure_dir(path.parent)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _md(s: str) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


# ----------------------------------------------------------------------------
# Sources of a document
# ----------------------------------------------------------------------------
_DEP_RE = re.compile(r"\\(input|include|InputIfFileExists|subfile|includegraphics|includepdf|bibliography|"
                     r"addbibresource|bibliographystyle|documentclass|usepackage|RequirePackage)\*?\s*"
                     r"(?:\[[^\]]*\]\s*)*(?=\{)")


def _resolve(paper: Path, kind: str, name: str, gpaths: list[str]) -> Path | None:
    if kind in ("input", "include", "InputIfFileExists", "subfile"):
        return decl.resolve_tex(paper, name)
    if kind in ("includegraphics", "includepdf"):
        for base in gpaths:
            stem = paper / base / name
            cands = [stem] if stem.suffix.lower() in GRAPHICS_EXT else [stem.with_name(stem.name + e)
                                                                         for e in GRAPHICS_EXT]
            hit = next((c for c in cands if c.is_file()), None)
            if hit:
                return hit
        return None
    ext = {"bibliography": ".bib", "bibliographystyle": ".bst", "documentclass": ".cls", "usepackage": ".sty",
           "RequirePackage": ".sty", "addbibresource": ""}[kind]
    p = paper / (name if name.endswith(ext) else name + ext)
    return p if p.is_file() else None


def static_dependencies(paper: Path, root: str) -> tuple[set[Path], list[str]]:
    """Local files that ``root`` (a .tex file in ``paper``) reads, following its inputs; and what did not resolve.

    Classes, packages and bibliography styles that are not in ``paper`` come from the TeX installation and are
    not listed; an input, graphic or .bib file that is missing (or outside ``paper``) is reported.
    """
    paper = Path(paper)
    start = paper / root
    found, unresolved, todo, seen = {start}, [], [start], set()
    while todo:
        f = todo.pop()
        if f in seen or not f.is_file():
            continue
        seen.add(f)
        txt = decl.read_tex(f)
        gpaths = [""]
        for m in re.finditer(r"\\graphicspath\s*(?=\{)", txt):
            gpaths += decl._groups(decl._group(txt, m.end())[0])
        for m in _DEP_RE.finditer(txt):
            kind = m.group(1)
            try:
                arg = decl._group(txt, m.end())[0]
            except decl.DeclarationsError:
                continue
            if "#" in arg or "\\" in arg:          # inside a macro definition, or a computed name
                continue
            multi = kind in ("bibliography", "usepackage", "RequirePackage")
            for name in ([a.strip() for a in arg.split(",")] if multi else [arg.strip()]):
                if not name:
                    continue
                p = _resolve(paper, kind, name, gpaths)
                if p is None:
                    if kind in ("input", "include", "subfile", "includegraphics", "includepdf", "bibliography",
                                "addbibresource"):
                        unresolved.append(f"\\{kind}{{{name}}} in {f.name}: file not found")
                    continue
                if not _within(p, paper):
                    unresolved.append(f"\\{kind}{{{name}}} in {f.name}: outside {paper.name}/")
                    continue
                found.add(p)
                if p.suffix == ".tex":
                    todo.append(p)
    return found, unresolved


def _generated(p: Path) -> bool:
    n = p.name
    return (p.suffix in GENERATED_EXT or n.endswith(".synctex.gz") or n.endswith("-eps-converted-to.pdf")
            or n.endswith(".run.xml"))


def recorded_dependencies(paper: Path, stem: str, exclude: tuple[Path, ...] = (),
                          build_dir: Path | None = None) -> set[Path] | None:
    """Source files under ``paper`` in the INPUT lines of ``stem.fls`` (None when there is no current .fls).

    The .fls is read in ``build_dir`` (default ``paper``); a file it records inside a build copy is mapped to the
    same relative path in ``paper`` (and left out when ``paper`` has no such file: it was made by the build).
    """
    build_dir = Path(build_dir) if build_dir is not None else Path(paper)
    fls, tex = build_dir / f"{stem}.fls", paper / f"{stem}.tex"
    if not fls.is_file() or not tex.is_file() or fls.stat().st_mtime < tex.stat().st_mtime:
        return None
    copy = build_dir.resolve() != Path(paper).resolve()
    pwd, out = build_dir, set()
    for line in fls.read_text(errors="replace").splitlines():
        if line.startswith("PWD "):
            pwd = Path(line[4:].strip())
        elif line.startswith("INPUT "):
            p = Path(line[6:].strip())
            p = p if p.is_absolute() else pwd / p
            if copy and _within(p, build_dir):         # (also when the build copy lies inside ``paper``)
                p = Path(paper) / p.resolve().relative_to(build_dir.resolve())
            if (p.is_file() and _within(p, paper) and not _generated(p)
                    and not any(_within(p, e) for e in exclude)):
                out.add(p.resolve())
    return out


def source_files(layout: Layout) -> tuple[list[Path], list[str], list[str]]:
    """Files of ``latex_source.zip`` (sorted), what was not resolved, and how they were found."""
    files, unresolved, how = set(), [], []
    for stem in (layout.main, layout.supplement):
        if not (layout.paper / f"{stem}.tex").is_file():
            continue
        found, unres = static_dependencies(layout.paper, f"{stem}.tex")
        files |= {p.resolve() for p in found}
        unresolved += unres
        rec = recorded_dependencies(layout.paper, stem, exclude=(layout.out,), build_dir=layout.build_dir)
        if rec is None:
            how.append(f"{stem}: \\input/\\includegraphics/\\bibliography chain ({len(found)} files; no current .fls)")
        else:
            extra = rec - {p.resolve() for p in found}
            files |= rec
            how.append(f"{stem}: \\input chain ({len(found)} files) plus {len(extra)} more from {stem}.fls")
    paper = layout.paper.resolve()
    return sorted(files, key=lambda p: p.relative_to(paper).as_posix()), unresolved, how


def strip_full_line_comments(txt: str) -> str:
    """Drop lines that hold only a comment (same typeset result; the provenance notes do not reach the journal)."""
    return "".join(ln for ln in txt.splitlines(keepends=True) if not re.match(r"^[ \t]*%", ln))


def compile_order(docs: list[str]) -> list[list[str]]:
    """latexmk argument lists: with a supplement, supplement and main twice (xr cross-references both ways)."""
    if len(docs) == 1:
        return [[f"{docs[0]}.tex"]]
    first = [f"{d}.tex" for d in docs]
    return [[a] for a in first] + [["-g", a] for a in first]


def readme_text(docs: list[str], bib: bool) -> str:
    order = "\n".join("    latexmk -pdf " + " ".join(a) for a in compile_order(docs))
    return (f"LaTeX sources of the manuscript{' and its supplement' if len(docs) > 1 else ''}.\n\n"
            f"Build with pdflatex{' and BibTeX' if bib else ''}"
            + (" (the documents cross-reference each other through xr-hyper, so the order matters)" if len(docs) > 1
               else "") + f":\n{order}\n\n"
            "numbers.tex holds every number of the text as a macro, generated from the analysis tables; tables/ and\n"
            "figures/ hold the generated tables and figure files.\n")


def build_zip(layout: Layout, files: list[Path], dest: Path) -> int:
    """Write ``latex_source.zip`` (comment-free .tex, fixed dates and modes); return the number of members."""
    paper = layout.paper.resolve()
    docs = [s for s in (layout.supplement, layout.main) if (layout.paper / f"{s}.tex").is_file()]
    tmp = dest.with_name(dest.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        def add(name: str, data: bytes) -> None:
            info = zipfile.ZipInfo(name, date_time=ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, data)

        for f in files:
            if f.suffix.lower() in TEX_SYNTAX_EXT:
                data = strip_full_line_comments(f.read_text(encoding="utf-8", errors="surrogateescape"))
                add(f.relative_to(paper).as_posix(), data.encode("utf-8", errors="surrogateescape"))
            else:
                add(f.relative_to(paper).as_posix(), f.read_bytes())
        add("README_LATEX.txt", readme_text(docs, any(f.suffix == ".bib" for f in files)).encode())
    os.replace(tmp, dest)
    return len(files) + 1


# ----------------------------------------------------------------------------
# Logs and the standalone compile
# ----------------------------------------------------------------------------


def _unwrap_log(text: str) -> str:
    """Join the lines TeX broke at max_print_line (79 characters) so that messages are whole again."""
    out, buf = [], ""
    for ln in text.splitlines():
        buf += ln
        if len(ln) != 79:
            out.append(buf)
            buf = ""
    if buf:
        out.append(buf)
    return "\n".join(out)


def log_summary(log: Path) -> dict:
    """Errors, undefined references and citations, warnings and bad boxes of a LaTeX log."""
    if not Path(log).is_file():
        return {"exists": False}
    t = _unwrap_log(Path(log).read_text(errors="replace"))
    warn = sorted({re.sub(r"\s+on input line \d+\.?|\s+on page \d+", "", w).strip()
                   for w in re.findall(r"(?:LaTeX|Package [\w-]+|Class [\w-]+) Warning: [^\n]+", t)})
    return {"exists": True,
            "errors": [ln.strip() for ln in re.findall(r"^! [^\n]*", t, re.M)][:5],
            "undefined_refs": sorted(set(re.findall(r"Reference `([^']*)' on page \d+ undefined", t))),
            "undefined_cites": sorted(set(re.findall(r"Citation `([^']*)' on page \d+ undefined", t))),
            "undefined_flag": bool(re.search(r"There were undefined (references|citations)", t)),
            "rerun": bool(re.search(r"Rerun to get|Label\(s\) may have changed", t)),
            "warnings": warn, "overfull": t.count("Overfull \\"), "underfull": t.count("Underfull \\")}


def _first_difference(a: str, b: str) -> str:
    la, lb = a.splitlines(), b.splitlines()
    for i, (x, y) in enumerate(zip(la, lb)):
        if x != y:
            return f"line {i + 1}: {x[:80]!r} vs {y[:80]!r}"
    return f"{len(la)} vs {len(lb)} lines"


def _member_text(name: str, data: bytes) -> str | None:
    """The text of a zip member, or None for an image, PDF, archive or other binary member."""
    if Path(name).suffix.lower() in BINARY_EXT or b"\x00" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def blank_todo_definitions(text: str) -> str:
    """``text`` with every definition of the ``\\TODO`` macro (with its body) blanked out, line ends kept."""
    out, i = [], 0
    for m in TODO_DEF_RE.finditer(text):
        if m.start() < i:
            continue
        try:
            _body, end = decl._group(text, m.end())
        except decl.DeclarationsError:
            end = m.end()
        out.append(text[i:m.start()])
        out.append(re.sub(r"[^\n]", " ", text[m.start():end]))
        i = end
    out.append(text[i:])
    return "".join(out)


def scan_zip(zp: Path) -> dict:
    """Draft markers and repository paths in every text member; full-line comments in the TeX-syntax members.

    Independent of the compile check: it reads the zip itself and needs no TeX installation.
    """
    res: dict = {"members": 0, "text_members": [], "comment_lines": [], "artefact_hits": []}
    with zipfile.ZipFile(zp) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            res["members"] += 1
            text = _member_text(info.filename, z.read(info))
            if text is None:
                continue
            res["text_members"].append(info.filename)
            tex_syntax = Path(info.filename).suffix.lower() in TEX_SYNTAX_EXT
            if tex_syntax:
                res["comment_lines"] += [f"{info.filename}:{n}" for n, ln in enumerate(text.splitlines(), start=1)
                                         if re.match(r"^[ \t]*%", ln)]
                text = blank_todo_definitions(text)
            for n, ln in enumerate(text.splitlines(), start=1):
                res["artefact_hits"] += [f"{info.filename}:{n}: {m.group(0)}" for m in ARTEFACT_RE.finditer(ln)]
    return res


def scan_problems(scan: dict) -> list[str]:
    probs = []
    if scan["comment_lines"]:
        probs.append(f"{len(scan['comment_lines'])} full-line comments left in the zip: {scan['comment_lines'][:8]}")
    if scan["artefact_hits"]:
        probs.append(f"{len(scan['artefact_hits'])} draft markers or repository paths in the zip: "
                     f"{scan['artefact_hits'][:8]}" + (" ..." if len(scan["artefact_hits"]) > 8 else ""))
    return probs


def check_zip(zp: Path, layout: Layout, timeout: float = 1800) -> dict:
    """Unzip into an empty temporary directory, compile there with latexmk, and summarise the result."""
    res: dict = {"ran": False, "runs": [], "docs": {}}
    missing = [t for t in ("latexmk", "pdflatex") if not shutil.which(t)]
    if missing:
        res["note"] = f"{' and '.join(missing)} not found"
        return res
    with tempfile.TemporaryDirectory(prefix="sagmb_latex_source_") as td:
        d = Path(td)
        with zipfile.ZipFile(zp) as z:
            bad = [n for n in z.namelist() if n.startswith("/") or ".." in Path(n).parts]
            if bad:
                res["note"] = f"unsafe member names {bad}"
                return res
            z.extractall(d)
        docs = [s for s in (layout.supplement, layout.main) if (d / f"{s}.tex").is_file()]
        if not docs:
            res["note"] = "no document in the zip"
            return res
        for args in compile_order(docs):
            try:
                r = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", *args],
                                   cwd=d, capture_output=True, timeout=timeout, env=common.thread_env(2))
                rc: int | str = r.returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
            res["runs"].append({"args": " ".join(args), "exit": rc})
        res["ran"] = True
        for s in docs:
            info = log_summary(d / f"{s}.log")
            pdf = d / f"{s}.pdf"
            info["pages"] = pdf_pages(pdf) if pdf.is_file() else None
            ref = layout.build_dir / f"{s}.pdf"
            a, b = pdf_text(pdf), pdf_text(ref)
            info["same_text"] = None if a is None or b is None else a == b
            if info["same_text"] is False:
                info["text_difference"] = _first_difference(b, a)
            res["docs"][s] = info
    return res


def zip_problems(chk: dict, where: str = "paper/sagmb") -> list[str]:
    """Problems of the standalone compile (``check_zip``); the text scan is ``scan_problems``."""
    if not chk.get("ran"):
        return [f"standalone compile of latex_source.zip not run ({chk.get('note', 'skipped')})"]
    probs = []
    if any(r["exit"] != 0 for r in chk["runs"]):
        probs.append("latexmk exit codes " + ", ".join(f"{r['args']}: {r['exit']}" for r in chk["runs"]))
    for s, info in chk["docs"].items():
        if not info.get("exists"):
            probs.append(f"{s}: no log after the standalone compile")
            continue
        if info["errors"]:
            probs.append(f"{s}: LaTeX errors {info['errors']}")
        if info["undefined_refs"] or info["undefined_cites"] or info["undefined_flag"]:
            probs.append(f"{s}: undefined references {info['undefined_refs']} / citations {info['undefined_cites']}")
        if info.get("same_text") is False:
            probs.append(f"{s}: the standalone PDF's text differs from {where}/{s}.pdf "
                         f"({info.get('text_difference', '')}); recompile {s}.tex or check the sources")
    return probs


# ----------------------------------------------------------------------------
# Abstract word count
# ----------------------------------------------------------------------------


def _checker():
    """``sagmb.paper_assets.checker`` (written in a parallel stage) or None, imported lazily; and why not."""
    try:
        from sagmb.paper_assets import checker
    except Exception as e:                               # noqa: BLE001 (any import failure means: not usable)
        return None, f"sagmb.paper_assets.checker not available ({type(e).__name__}: {e})"
    return checker, ""


def _checker_count(checker, layout: Layout) -> tuple[int | None, str, str]:
    """(words, method, note) from the checker: its word-count function, else the pieces ``check_paper`` uses."""
    for fname in ("abstract_word_count", "abstract_words", "count_abstract_words"):
        fn = getattr(checker, fname, None)
        if not callable(fn):
            continue
        for args in ((layout.paper,), ()):
            try:
                n = fn(*args)
            except TypeError:
                continue
            except Exception as e:                       # noqa: BLE001
                return None, "", f"checker.{fname} failed: {type(e).__name__}: {e}"
            n = n.get("words") if isinstance(n, dict) else n
            if isinstance(n, int):
                return n, f"sagmb.paper_assets.checker.{fname}", ""
            return None, "", f"checker.{fname} returned {type(n).__name__}, not a word count"
    parts = ("abstract_source", "parse_numbers", "expand_macros", "latex_words", "strip_comments")
    if not all(callable(getattr(checker, n, None)) for n in parts):
        return None, "", "sagmb.paper_assets.checker has no abstract word count"
    try:
        ab = checker.abstract_source(layout.paper)
        if ab is None:
            return None, "", "the checker finds no abstract"
        fname, txt = ab[0], ab[1]
        nt = layout.paper / "numbers.tex"
        defs = checker.parse_numbers(nt.read_text() if nt.is_file() else "")
        n = len(checker.latex_words(checker.expand_macros(checker.strip_comments(txt), defs)))
    except Exception as e:                               # noqa: BLE001
        return None, "", f"checker word count failed: {type(e).__name__}: {e}"
    return n, (f"sagmb.paper_assets.checker, as check_paper counts it (latex_words of {fname} after "
               "expand_macros; an inline-math span or a citation is one word)"), ""


def abstract_count(layout: Layout, use_checker: bool = True) -> dict:
    """Words of the rendered abstract: ``sagmb.paper_assets.checker`` if usable, else the plain-text rendering."""
    res = {"words": None, "limit": ABSTRACT_MAX_WORDS, "method": "", "note": ""}
    main_tex = layout.paper / f"{layout.main}.tex"
    if use_checker:
        checker, why = _checker()
        if checker is not None:
            n, method, why = _checker_count(checker, layout)
            if n is not None:
                res.update(words=n, method=method)
                return res
        res["note"] = why
    if not main_tex.is_file():
        res["note"] = (res["note"] + "; " if res["note"] else "") + f"{main_tex.name} missing"
        return res
    try:
        body = decl.document_body(layout.paper, layout.main)
        m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body, re.S)
        if not m:
            res["note"] = (res["note"] + "; " if res["note"] else "") + "no abstract environment in main.tex"
            return res
        text = " ".join(decl.tex_to_paragraphs(m.group(1), decl.load_context(layout.paper, layout.main,
                                                                              layout.build_dir), strict=False))
    except decl.DeclarationsError as e:
        res["note"] = (res["note"] + "; " if res["note"] else "") + f"abstract not readable: {e}"
        return res
    res.update(words=sum(1 for w in text.split() if re.search(r"\w", w)),
               method="plain-text rendering of the abstract with the macros expanded (build_declarations.py); "
                      "words are whitespace-separated tokens with a letter or digit")
    return res


def checker_problems(layout: Layout, use_checker: bool = True) -> dict:
    """The problems ``sagmb.paper_assets.checker.check_paper`` finds in the paper (format rules, numbers, wording)."""
    if not use_checker:
        return {"ran": False, "note": "not used", "problems": []}
    checker, why = _checker()
    fn = getattr(checker, "check_paper", None) if checker is not None else None
    if not callable(fn):
        return {"ran": False, "note": why or "the checker has no check_paper", "problems": []}
    try:
        return {"ran": True, "note": "", "problems": [str(p) for p in fn(layout.paper)]}
    except Exception as e:                               # noqa: BLE001
        return {"ran": False, "note": f"check_paper failed: {type(e).__name__}: {e}", "problems": []}


# ----------------------------------------------------------------------------
# Figures and alt text
# ----------------------------------------------------------------------------


def included_graphics(paper: Path, stem: str) -> tuple[list[str], list[str]]:
    """Stems of the graphics ``stem.tex`` includes (with its inputs), in order of first inclusion; and the
    ``\\includegraphics`` arguments that are computed (a macro or parameter), which cannot be matched to a file."""
    if not (Path(paper) / f"{stem}.tex").is_file():
        return [], []
    body = decl.document_body(paper, stem)
    stems: list[str] = []
    computed: list[str] = []
    for m in re.finditer(r"\\includegraphics\*?\s*(?:\[[^\]]*\]\s*)*\{([^}]*)\}", body):
        arg = m.group(1).strip()
        if "#" in arg or "\\" in arg:
            computed.append(arg)
            continue
        name = Path(arg).name
        s = Path(name).stem if Path(name).suffix.lower() in GRAPHICS_EXT else name
        if s and s not in stems:
            stems.append(s)
    return stems, computed


FIGURE_PREFERENCE = {"tif": (".tif", ".tiff", ".eps"), "eps": (".eps", ".tif", ".tiff")}


def select_figures(layout: Layout, prefer: str = "tif") -> dict:
    """The figure files to submit: for each graphic ``main.tex`` includes, its TIF/EPS file of the same stem.

    One file per figure (the ``prefer`` format when both exist; all with "both"): the figure module writes
    identical TIF and EPS renderings of every figure, and uploading one of them avoids duplicates in the
    submission system.  Returned besides: the main graphics without a TIF/EPS file (``no_file``), the files of
    graphics only the supplement includes (``supplementary``, not submitted separately), the TIF/EPS files that
    neither document includes (``unreferenced``, a failed check: a stray or outdated file is never submitted),
    and the computed graphic names of either document (``computed``).
    """
    figdir = layout.figures
    cands = sorted((p for p in figdir.iterdir() if p.is_file() and p.suffix.lower() in FIGURE_EXT),
                   key=_natural) if figdir.is_dir() else []
    main_stems, main_computed = included_graphics(layout.paper, layout.main)
    supp_stems, supp_computed = included_graphics(layout.paper, layout.supplement)
    sel = {"files": [c for st in main_stems for c in cands if c.stem == st],
           "method": f"the TIF/EPS file of each graphic that {layout.main}.tex includes, in order of inclusion",
           "main_graphics": main_stems,
           "no_file": [st for st in main_stems if not any(c.stem == st for c in cands)],
           "supplementary": [c.name for c in cands if c.stem in supp_stems and c.stem not in main_stems],
           "unreferenced": [c.name for c in cands if c.stem not in main_stems and c.stem not in supp_stems],
           "computed": [f"{layout.main}.tex: {a}" for a in main_computed]
                       + [f"{layout.supplement}.tex: {a}" for a in supp_computed],
           "alternatives": []}
    if prefer != "both":
        order = FIGURE_PREFERENCE[prefer]
        best: dict[str, Path] = {}
        for f in sel["files"]:
            if f.stem not in best or order.index(f.suffix.lower()) < order.index(best[f.stem].suffix.lower()):
                best[f.stem] = f
        sel["alternatives"] = [f.name for f in sel["files"] if best[f.stem] != f]
        sel["files"] = [f for f in sel["files"] if best[f.stem] == f]
        sel["method"] += f"; one file per figure ({prefer.upper()} preferred)"
    return sel


def figure_info(p: Path) -> dict:
    """Format, size and resolution of a TIF or EPS figure file, and whether it meets the journal's rules."""
    info = {"file": p.name, "format": "", "pixels": "", "dpi": "", "compression": "", "ok": False, "detail": ""}
    if p.suffix.lower() in (".tif", ".tiff"):
        try:
            from PIL import Image
            with Image.open(p) as im:
                dpi, comp, (w, h), mode = im.info.get("dpi"), im.info.get("compression"), im.size, im.mode
        except Exception as e:                                       # noqa: BLE001
            info["detail"] = f"cannot read: {type(e).__name__}: {e}"
            return info
        dmin = min(float(x) for x in dpi) if dpi else None
        probs = []
        if dmin is None:
            probs.append("no resolution tag")
        elif dmin < MIN_DPI - 0.5:
            probs.append(f"{dmin:.0f} dpi < {MIN_DPI}")
        if comp != "tiff_lzw":
            probs.append(f"compression {comp or 'none'}, not LZW")
        info.update(format=f"TIFF {mode}", pixels=f"{w} x {h}", dpi=f"{dmin:.0f}" if dmin else "",
                    compression=comp or "none", ok=not probs,
                    detail="; ".join(probs) or (f"{w / dmin * 2.54:.1f} x {h / dmin * 2.54:.1f} cm" if dmin else ""))
        return info
    head = p.read_bytes()[:65536]
    if head[:4] == b"\xc5\xd0\xd3\xc6":                             # DOS EPS binary header (with preview)
        off = int.from_bytes(head[4:8], "little")
        with open(p, "rb") as fh:
            fh.seek(off)
            head = fh.read(65536)
    first = head.split(b"\n", 1)[0]
    bb = re.search(rb"%%BoundingBox:\s*(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)", head)
    probs = []
    if not (first.startswith(b"%!PS-Adobe") and b"EPSF" in first):
        probs.append("no EPSF header")
    if not bb:
        probs.append("no %%BoundingBox")
    size = ""
    if bb:
        x0, y0, x1, y1 = (float(v) for v in bb.groups())
        size = f"{(x1 - x0) / 72 * 2.54:.1f} x {(y1 - y0) / 72 * 2.54:.1f} cm"
    info.update(format="EPS", compression="-", ok=not probs, detail="; ".join(probs) or size)
    return info


def _alt_table(figdir: Path) -> dict[str, str]:
    """Alt texts of ``figures/alt_text.csv`` (columns figure/file/stem/name and alt_text/alt), keyed by stem."""
    p = figdir / "alt_text.csv"
    if not p.is_file():
        return {}
    out = {}
    with open(p, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = next((row[k] for k in ("figure", "file", "stem", "name") if row.get(k)), None)
            val = next((row[k] for k in ("alt_text", "alt", "alttext") if row.get(k)), None)
            if key and val:
                k = Path(key.strip()).name
                out[Path(k).stem if Path(k).suffix.lower() in GRAPHICS_EXT else k] = " ".join(val.split())
    return out


def alt_text(p: Path, table: dict[str, str]) -> tuple[str | None, str]:
    """Alt text of a figure file and where it came from."""
    for pat in ALT_SIDECARS:
        sc = p.parent / pat.format(stem=p.stem, name=p.name)
        if not sc.is_file():
            continue
        if sc.suffix == ".json":
            try:
                data = json.loads(sc.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                continue
            val = next((data[k] for k in ("alt_text", "alt", "alttext")
                        if isinstance(data, dict) and isinstance(data.get(k), str)), None)
            if val is None:
                continue
        else:
            val = sc.read_text(encoding="utf-8")
        return " ".join(val.split()), sc.name
    if p.stem in table:
        return table[p.stem], "alt_text.csv"
    return None, ""


def alt_status(text: str | None) -> str:
    if not text:
        return "missing"
    n = len(text)
    return f"short ({n} < {ALT_MIN})" if n < ALT_MIN else f"long ({n} > {ALT_MAX})" if n > ALT_MAX else "ok"


# ----------------------------------------------------------------------------
# Assembly
# ----------------------------------------------------------------------------


def _newest(files) -> Path | None:
    files = [f for f in files if Path(f).is_file()]
    return max(files, key=lambda f: f.stat().st_mtime) if files else None


def _differing_copies(layout: Layout, deps) -> list[str]:
    """Sources (paths relative to ``paper``) whose copy in the build directory is missing or differs."""
    paper = layout.paper.resolve()
    out = []
    for f in sorted(deps, key=lambda p: Path(p).resolve().relative_to(paper).as_posix()):
        rel = Path(f).resolve().relative_to(paper)
        cp = layout.build_dir / rel
        if not cp.is_file() or cp.read_bytes() != Path(f).read_bytes():
            out.append(rel.as_posix())
    return out


def _copy_documents(layout: Layout, rep: dict) -> None:
    for name, stem, desc in layout.documents():
        src, dst = layout.build_dir / f"{stem}.pdf", layout.out / name
        row = {"file": name, "content": desc, "pages": None, "status": "ok"}
        if not src.is_file():
            dst.unlink(missing_ok=True)                 # never leave a stale copy from an earlier run
            row["status"] = "MISSING"
            hint = "" if layout.in_place else "; or pass the --build-dir it was compiled in"
            rep["missing"].append(f"{name}: {src.name} not found in {layout.where} (compile {stem}.tex{hint})")
        else:
            shutil.copy2(src, dst)
            row["pages"] = pdf_pages(dst)
            tex = layout.paper / f"{stem}.tex"
            try:
                deps = static_dependencies(layout.paper, tex.name)[0] if tex.is_file() else set()
            except decl.DeclarationsError as e:
                deps = set()
                rep["problems"].append(f"{name}: sources of {tex.name} not readable ({e}); staleness not checked")
            new = _newest(deps)
            if new is not None and new.stat().st_mtime > src.stat().st_mtime + 1:
                row["status"] = "stale"
                rep["problems"].append(f"{name}: {src.name} is older than {new.name}; recompile {stem}.tex")
            diff = [] if layout.in_place else _differing_copies(layout, deps)
            if diff:                                    # compiled from other sources than those in paper/sagmb
                row["status"] = "stale"
                rep["problems"].append(f"{name}: compiled from sources that differ from paper/sagmb: "
                                       f"{', '.join(diff[:8])}" + (" ..." if len(diff) > 8 else "")
                                       + f" (copy paper/sagmb to {layout.where} again and recompile {stem}.tex)")
        rep["files"].append(row)


def _declarations(layout: Layout, rebuild: bool, rep: dict) -> None:
    dl = layout.declarations()
    row = {"file": dl.docx.name, "content": "Ethical and Legal Declarations form (official template; answers from "
                                            "the declaration sections of main.tex)", "pages": None, "status": "ok"}
    why: list[str] = []
    if rebuild:
        try:
            decl.build(dl)
        except decl.OpenTodoError:                  # open \TODO markers only: a draft for the author to read
            try:
                decl.build(dl, draft=True)
                row["status"] = "DRAFT"
            except decl.DeclarationsError as e2:
                why = ["no draft either: " + p for p in e2.problems]
        except decl.DeclarationsError as e:
            why = list(e.problems)
        if why:                                     # never leave a form built from an older manuscript
            dl.docx.unlink(missing_ok=True)
            dl.txt.unlink(missing_ok=True)
    probs = decl.check(dl)
    if not dl.docx.is_file():
        row["status"] = "MISSING"
        if why:                                     # every problem of the failed build, one entry each
            rep["missing"] += [f"{dl.docx.name}: {p}" for p in why]
        else:
            rep["missing"].append(f"{dl.docx.name}: {probs[0] if probs else 'not built'}")
            rep["problems"] += [f"declarations: {p}" for p in probs[1:]]
    elif probs:
        row["status"] = "DRAFT" if row["status"] == "DRAFT" else "FAILS CHECK"
        rep["problems"] += [f"declarations: {p}" for p in probs]
    rep["files"].append(row)
    if dl.txt.is_file():
        rep["files"].append({"file": dl.txt.name, "content": "Text read back from the declarations form "
                                                             "(for checking; not for upload)",
                             "pages": None, "status": row["status"]})


def _figures(layout: Layout, rep: dict, prefer: str = "tif") -> None:
    figout = layout.out / "figures"
    if figout.is_dir():
        shutil.rmtree(figout)                           # managed folder: rebuilt from scratch each run
    sel = select_figures(layout, prefer)
    rep["figure_method"] = sel["method"]
    table = _alt_table(layout.figures) if layout.figures.is_dir() else {}
    rows = []
    if not sel["main_graphics"]:
        rep["missing"].append(f"figures: {layout.main}.tex includes no graphic yet (the figure files are made by "
                              "`PYTHONPATH=src python -m sagmb.make_paper_assets figures`)")
    if sel["unreferenced"]:
        rep["problems"].append(f"figures: {len(sel['unreferenced'])} TIF/EPS files in {layout.figures.name}/ that "
                               f"neither {layout.main}.tex nor {layout.supplement}.tex includes, not submitted: "
                               f"{', '.join(sel['unreferenced'])} (include them or remove them)")
    if sel["computed"]:
        rep["problems"].append(f"figures: \\includegraphics with a computed name, not matched to a file: "
                               f"{'; '.join(sel['computed'])}")
    if sel["files"]:
        common.ensure_dir(figout)
    for p in sel["files"]:
        shutil.copy2(p, figout / p.name)
        info = figure_info(p)
        text, source = alt_text(p, table)
        info.update(alt_text=text or "", alt_chars=len(text or ""), alt_status=alt_status(text), alt_source=source)
        rows.append(info)
        if not info["ok"]:
            rep["problems"].append(f"figure {p.name}: {info['detail']}")
        if info["alt_status"] != "ok":
            rep["problems"].append(f"figure {p.name}: alt text {info['alt_status']}")
        rep["files"].append({"file": f"figures/{p.name}", "content": f"Figure file ({info['format'] or '?'})",
                             "pages": None, "status": "ok" if info["ok"] else "CHECK"})
    for st in sel["no_file"]:
        rep["missing"].append(f"figure {st}: included by {layout.main}.tex but no {st}.tif/.eps in figures/")
    rep["figures"], rep["figures_alt"] = rows, sel["alternatives"]
    rep["figures_supplementary"], rep["figures_unreferenced"] = sel["supplementary"], sel["unreferenced"]
    alt = layout.out / "alt_text.csv"
    if rows:
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["file", "figure", "alt_text", "characters", "status", "source"])
        for r in rows:
            w.writerow([r["file"], Path(r["file"]).stem, r["alt_text"], r["alt_chars"], r["alt_status"],
                        r["alt_source"]])
        _write_atomic(alt, buf.getvalue())
        rep["files"].append({"file": alt.name, "content": "Alt text of each figure file (for the submission form)",
                             "pages": None, "status": "ok" if all(r["alt_status"] == "ok" for r in rows) else "CHECK"})
    else:
        alt.unlink(missing_ok=True)


def _latex_source(layout: Layout, compile_check: bool, timeout: float, rep: dict) -> None:
    zp = layout.out / "latex_source.zip"
    if not (layout.paper / f"{layout.main}.tex").is_file():
        zp.unlink(missing_ok=True)
        rep["missing"].append(f"latex_source.zip: {layout.main}.tex not found")
        rep["zip"] = {"ran": False, "note": "no main.tex"}
        return
    files, unresolved, how = source_files(layout)
    rep["zip_how"], rep["zip_unresolved"] = how, unresolved
    rep["problems"] += [f"latex sources: {u}" for u in unresolved]
    n = build_zip(layout, files, zp)
    rep["files"].append({"file": zp.name, "content": f"LaTeX sources of main.tex and supplement.tex ({n} files, "
                                                     "comment lines removed; scan and standalone compile below)",
                         "pages": None, "status": "ok"})
    scan = scan_zip(zp)                             # always, also with --skip-compile or without latexmk
    rep["zip_scan"] = scan
    probs = scan_problems(scan)
    if not compile_check:
        rep["zip"] = {"ran": False, "note": "skipped with --skip-compile"}
        rep["problems"].append("standalone compile of latex_source.zip not run (--skip-compile)")
    else:
        rep["zip"] = check_zip(zp, layout, timeout)
        probs += zip_problems(rep["zip"], layout.where)
    rep["problems"] += [f"latex_source.zip: {p}" for p in probs]
    if probs:
        rep["files"][-1]["status"] = "FAILS CHECK"


def _manuscript_facts(layout: Layout) -> dict:
    """What the open items need to know about the sources (Zenodo DOI, ORCID, cover-letter date)."""
    facts = {"zenodo": [], "orcid": False, "cover_tex": False, "cover_today": False, "cover_pdf_date": None}
    main_tex = layout.paper / f"{layout.main}.tex"
    if main_tex.is_file():
        try:
            body = decl.read_tex(main_tex) + decl.document_body(layout.paper, layout.main)
        except decl.DeclarationsError:
            body = decl.read_tex(main_tex)
        facts["zenodo"] = sorted(set(re.findall(r"10\.5281/zenodo\.\d+", body)))
        facts["orcid"] = ORCID in body
    cover = layout.paper / f"{layout.cover}.tex"
    if cover.is_file():
        facts["cover_tex"] = True
        facts["cover_today"] = "\\today" in decl.read_tex(cover)
    pdf = layout.build_dir / f"{layout.cover}.pdf"
    if pdf.is_file():
        facts["cover_pdf_date"] = date.fromtimestamp(pdf.stat().st_mtime).isoformat()
    return facts


def open_items(layout: Layout, rep: dict) -> list[str]:
    f = rep["facts"]
    items = [
        "**Commit and push** the `sagmb` branch of `Biodyn-AI/beyond-pairwise` before submitting (the agents never "
        "commit); the manuscript and the declarations cite the repository.",
        "**Zenodo DOI.** " + (
            f"main.tex cites {', '.join(f['zenodo'])}: confirm that it resolves to the release of the submitted "
            "commit and that the release holds every table." if f["zenodo"] else
            "No Zenodo DOI (10.5281/zenodo.N) in main.tex yet: make the Zenodo release of the repository and tables "
            "at submission, put its DOI into the Data availability section (and the reference list), and rebuild "
            "the declarations form and this folder."),
        "**Suggested referees** (mandatory): at least three, each with name, full postal address and e-mail; none "
        f"from the editorial board or a guest editor. The candidates, affiliations and verified e-mails are in "
        f"`{REFEREE_FILE}`, section 6 (outside the public repository); the postal addresses still have to be added.",
        "**No concurrent submission.** Confirm the status of every earlier submission of this work and that no "
        "journal is considering any version of it; say in the cover letter that the manuscript is not published or "
        "under consideration elsewhere, and disclose the related manuscripts and earlier versions listed in "
        f"`{PLAN_FILE}`, section 6 (outside the public repository).",
        f"**ORCID** {ORCID}: " + ("shown on the title page of main.tex" if f["orcid"] else
                                  "not found in main.tex; add it to the title page") +
        "; enter it in the ScholarOne author record too.",
        "**Cover letter date.** " + (
            f"`{layout.cover}.tex` not found in paper/sagmb: write the cover letter (its disclosures are listed in "
            f"`{PLAN_FILE}`, section 6)." if not f["cover_tex"] else
            (f"`{layout.cover}.tex` is dated with `\\today`: recompile it on the day of submission and rerun this "
             "script" + (f" (the current PDF was compiled on {f['cover_pdf_date']})." if f["cover_pdf_date"]
                         else ".")) if f["cover_today"] else
            f"`{layout.cover}.tex` has a fixed date: make it the submission date."),
        "**Declarations form.** Open the .docx and read the answers: they are the declaration sections of main.tex "
        "word for word, and the typeset article uses the form's text where the two differ, so rebuild the form "
        "after every change to those sections. The template asks for no signature.",
        "**Title page.** Corresponding author marked with an asterisk, with e-mail; running head of at most 75 "
        "characters; full affiliation (Department of Computer Science, University of T\u00fcbingen, Sand 14, "
        "72076 T\u00fcbingen, Germany).",
        "**Alt text.** Paste the text of `alt_text.csv` into the submission form if it asks for alt text "
        f"({ALT_MIN}-{ALT_MAX} characters, not repeating the caption).",
        f"**Submission system** ({SCHOLARONE}): Original Research Article, regular issue (not the Statistical AI "
        "special issue). Upload the manuscript PDF (reference file), `latex_source.zip`, the figure files, "
        "`supplement.pdf`, the declarations .docx and the cover letter; enter the suggested referees.",
    ]
    if not rep["zip"].get("ran"):
        items.append("**Standalone compile.** Run this script without `--skip-compile` before uploading "
                     "`latex_source.zip`.")
    return items


def _checklist(layout: Layout, rep: dict) -> str:
    L = [f"# Submission checklist: SAGMB, \"{rep['title']}\"", "",
         f"Assembled {rep['when']} by `paper/sagmb/build_submission.py` (git HEAD `{common.git_head()[:12] or '?'}`); "
         f"sources from paper/sagmb, compiled documents (PDF, aux, log, fls) from "
         f"{'paper/sagmb (in-place build)' if layout.in_place else f'the build directory `{layout.where}`'}.",
         "", f"**Overall: {'PASS' if rep['ok'] else 'FAIL'}** ({len(rep['missing'])} missing inputs, "
             f"{len(rep['problems'])} failed checks).", "", "## Files", "",
         "| file | content | pages | size (KiB) | SHA-256 | status |", "|---|---|---:|---:|---|---|"]
    for r in rep["files"]:
        p = layout.out / r["file"]
        size, sha = (f"{p.stat().st_size / 1024:,.0f}", f"`{common.sha256_file(p)}`") if p.is_file() else ("-", "-")
        L.append(f"| `{r['file']}` | {_md(r['content'])} | {r['pages'] if r['pages'] is not None else '-'} | {size} | "
                 f"{sha} | {r['status']} |")
    L += ["", "## Missing inputs and failed checks", ""]
    L += [f"- MISSING: {_md(m)}" for m in rep["missing"]] + [f"- FAILED: {_md(p)}" for p in rep["problems"]]
    if not rep["missing"] and not rep["problems"]:
        L.append("- none")
    a = rep["abstract"]
    L += ["", "## Checks", "",
          "- Abstract: " + (f"{a['words']} words (limit {a['limit']}; "
                            f"{'within' if a['words'] <= a['limit'] else 'OVER'} the limit); {a['method']}"
                            if a["words"] is not None else "not counted")
          + (f". Note: {a['note']}" if a["note"] else ".")]
    c = rep.get("checker", {})
    if c.get("ran"):
        L.append("- Manuscript checker (`sagmb.paper_assets.checker.check_paper`): "
                 + (f"{len(c['problems'])} problems" if c["problems"] else "no problems")
                 + (":" if c["problems"] else "."))
        L += [f"  - {_md(p)}" for p in c["problems"][:CHECKER_LINES]]
        if len(c["problems"]) > CHECKER_LINES:
            L.append(f"  - ... and {len(c['problems']) - CHECKER_LINES} more "
                     "(`PYTHONPATH=src python -m sagmb.paper_assets.checker`)")
    else:
        L.append(f"- Manuscript checker: not run ({c.get('note', '-')}).")
    L.append(f"- Figures ({rep.get('figure_method', '-')}): " + (f"{len(rep['figures'])} files" if rep.get("figures")
                                                                  else "none"))
    if rep.get("figures"):
        L += ["", "| file | format | pixels | dpi | compression | size / problems | alt text | alt source |",
              "|---|---|---|---:|---|---|---|---|"]
        for r in rep["figures"]:
            L.append(f"| `{r['file']}` | {r['format']} | {r['pixels']} | {r['dpi']} | {r['compression']} | "
                     f"{_md(r['detail'])} | {r['alt_chars']} chars, {r['alt_status']} | {r['alt_source'] or '-'} |")
        L.append("")
    if rep.get("figures_supplementary"):
        L.append(f"- Supplementary figure files (inside supplement.pdf, not submitted separately): "
                 f"{', '.join(rep['figures_supplementary'])}")
    if rep.get("figures_unreferenced"):
        L.append(f"- Figure files included by neither document (FAILED, not submitted): "
                 f"{', '.join(rep['figures_unreferenced'])}")
    if rep.get("figures_alt"):
        L.append(f"- Same figures in the other format, not submitted (`--figure-format both` adds them): "
                 f"{', '.join(rep['figures_alt'])}")
    z = rep["zip"]
    if rep.get("zip_how"):
        L.append("- `latex_source.zip` contents: " + "; ".join(rep["zip_how"])
                 + (f"; unresolved: {'; '.join(rep['zip_unresolved'])}" if rep.get("zip_unresolved") else "") + ".")
    sc = rep.get("zip_scan")
    if sc:
        hits = sc["artefact_hits"]
        L.append(f"- Scan of `latex_source.zip` ({len(sc['text_members'])} of {sc['members']} members read as text, "
                 "README_LATEX.txt included; independent of the compile): full-line comments left in the TeX-syntax "
                 f"members: {len(sc['comment_lines'])}; draft markers or repository paths: "
                 + (f"{len(hits)}" + (":" if hits else "") if hits else "none."))
        L += [f"  - {_md(h)}" for h in hits[:CHECKER_LINES]]
        if len(hits) > CHECKER_LINES:
            L.append(f"  - ... and {len(hits) - CHECKER_LINES} more")
    if z.get("ran"):
        runs = ", ".join(f"`latexmk -pdf {r['args']}` -> {r['exit']}" for r in z["runs"])
        L.append(f"- Standalone compile (zip unzipped into an empty temporary directory): {runs}.")
        for s, i in z["docs"].items():
            if not i.get("exists"):
                L.append(f"  - {s}: no log")
                continue
            L.append(f"  - {s}: {i['pages'] if i['pages'] is not None else '?'} pages; errors "
                     f"{i['errors'] or 'none'}; undefined references {i['undefined_refs'] or 'none'}; undefined "
                     f"citations {i['undefined_cites'] or 'none'}; text identical to {layout.where}/{s}.pdf: "
                     f"{'n/a' if i['same_text'] is None else i['same_text']}"
                     + (f" ({_md(i.get('text_difference', ''))})" if i["same_text"] is False else "")
                     + f"; warnings {len(i['warnings'])}; overfull {i['overfull']}, underfull {i['underfull']}.")
    else:
        L.append(f"- Standalone compile of `latex_source.zip`: not run ({z.get('note', '-')}).")
    L += ["", f"## LaTeX warnings of the compiled documents in {layout.where}", ""]
    for stem in (layout.main, layout.supplement, layout.cover):
        i = log_summary(layout.build_dir / f"{stem}.log")
        if not i["exists"]:
            L.append(f"- {stem}: no log (not compiled)")
            continue
        L.append(f"- {stem}: errors {len(i['errors'])}, undefined references {len(i['undefined_refs'])}, "
                 f"undefined citations {len(i['undefined_cites'])}, overfull boxes {i['overfull']}, underfull boxes "
                 f"{i['underfull']}" + ("; rerun needed" if i["rerun"] else "")
                 + (f"; warnings: {_md('; '.join(i['warnings']))}" if i["warnings"]
                    else "; no LaTeX or package warnings"))
    L += ["", "## Open items for the author", ""]
    L += [f"{k}. {item}" for k, item in enumerate(rep["open_items"], start=1)]
    return "\n".join(L) + "\n"


def _title(layout: Layout) -> str:
    p = layout.paper / f"{layout.main}.tex"
    if not p.is_file():
        return "(no main.tex)"
    tex = decl.read_tex(p)
    m = re.search(r"\\title\s*(?=\{)", tex)
    if not m:
        return "(untitled)"
    try:
        ctx = decl.load_context(layout.paper, layout.main, layout.build_dir)
        return " ".join(decl.tex_to_paragraphs(decl._group(tex, m.end())[0], ctx, strict=False)) or "(untitled)"
    except decl.DeclarationsError:
        return "(untitled)"


def assemble(layout: Layout | None = None, compile_check: bool = True, declarations: bool = True,
             timeout: float = 1800, use_checker: bool = True, figure_format: str = "tif") -> dict:
    """Build the submission folder and its checklist; return the report (``ok`` True when everything passes)."""
    layout = layout or Layout()
    common.ensure_dir(layout.out)
    rep: dict = {"files": [], "missing": [], "problems": [], "zip": {}, "figures": [],
                 "when": f"{datetime.now():%Y-%m-%d %H:%M}", "title": _title(layout)}
    steps = (("documents", lambda: _copy_documents(layout, rep)),
             ("declarations", lambda: _declarations(layout, declarations, rep)),
             ("figures", lambda: _figures(layout, rep, figure_format)),
             ("latex sources", lambda: _latex_source(layout, compile_check, timeout, rep)))
    for name, step in steps:
        try:
            step()
        except Exception as e:                      # noqa: BLE001 (one broken input must not stop the others)
            rep["problems"].append(f"{name}: step failed: {type(e).__name__}: {e}")
    rep.setdefault("zip", {})
    try:
        rep["abstract"] = abstract_count(layout, use_checker)
    except Exception as e:                          # noqa: BLE001
        rep["abstract"] = {"words": None, "limit": ABSTRACT_MAX_WORDS, "method": "", "note": f"failed: {e}"}
    rep["checker"] = checker_problems(layout, use_checker)
    c = rep["checker"]
    if c["ran"] and c["problems"]:
        kinds: dict[str, int] = {}
        for p in c["problems"]:
            k = re.search(r"\[([\w-]+)\]", p)
            kinds[k.group(1) if k else "?"] = kinds.get(k.group(1) if k else "?", 0) + 1
        rep["problems"].append(f"manuscript checker: {len(c['problems'])} problems ("
                               + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())) + "; list under Checks)")
    elif not c["ran"] and use_checker:
        rep["missing"].append(f"manuscript checker not run: {c['note']}")
    a = rep["abstract"]
    if a["words"] is None:
        rep["missing"].append(f"abstract word count: {a['note'] or 'not available'}")
    elif a["words"] > a["limit"]:
        rep["problems"].append(f"abstract: {a['words']} words > {a['limit']}")
    try:
        rep["facts"] = _manuscript_facts(layout)
    except Exception as e:                          # noqa: BLE001
        rep["facts"] = {"zenodo": [], "orcid": False, "cover_tex": False, "cover_today": False,
                        "cover_pdf_date": None}
        rep["problems"].append(f"manuscript facts: {type(e).__name__}: {e}")
    rep["open_items"] = open_items(layout, rep)
    rep["ok"] = not rep["missing"] and not rep["problems"]
    _write_atomic(layout.out / "SUBMISSION_CHECKLIST.md", _checklist(layout, rep))
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Assemble paper/sagmb/submission/ and SUBMISSION_CHECKLIST.md.")
    ap.add_argument("--skip-compile", action="store_true", help="do not compile latex_source.zip standalone")
    ap.add_argument("--no-declarations", action="store_true", help="check the existing declarations form only")
    ap.add_argument("--timeout", type=float, default=1800, help="seconds per latexmk run (default 1800)")
    ap.add_argument("--figure-format", choices=("tif", "eps", "both"), default="tif",
                    help="figure file to submit when both a TIF and an EPS exist (default tif)")
    ap.add_argument("--build-dir", type=Path,
                    help="directory where main.tex, supplement.tex and cover_letter.tex were compiled (their PDF, "
                         "aux, log and fls files are read there; default: paper/sagmb itself)")
    a = ap.parse_args(argv)
    if a.build_dir is not None and not a.build_dir.is_dir():
        ap.error(f"--build-dir {a.build_dir}: not a directory")
    layout = Layout() if a.build_dir is None else Layout(build=a.build_dir.resolve())
    rep = assemble(layout, compile_check=not a.skip_compile, declarations=not a.no_declarations, timeout=a.timeout,
                   figure_format=a.figure_format)
    out = layout.out / "SUBMISSION_CHECKLIST.md"
    print(f"[submission] {out}: {'PASS' if rep['ok'] else 'FAIL'} "
          f"({len(rep['missing'])} missing, {len(rep['problems'])} failed)")
    for m in rep["missing"]:
        print("[submission] MISSING:", m)
    for p in rep["problems"]:
        print("[submission] FAILED:", p)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
