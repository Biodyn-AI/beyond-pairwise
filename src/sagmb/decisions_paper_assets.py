"""Decision-log rows of the paper-assets machinery (module ``paper_assets``): implementation choices of the number
binding, the manuscript checker, the tables and the figure export that do not depend on any result.

``DESIGN_F1`` holds the two rows that the keys of the F1 write name (dated ``DATE_F1``).  ``shared.wording_rule``
gives the exactly-one enumeration of the licensed-sentence slots to the row ``pa_wording_exactly_one``, which is
restated to cover it and the guard.  ``assoc.decision`` asks for a row that supersedes ``pa_tost_outcomes`` for
the C4 application outcomes: ``pa_assoc_outcome_labels``.  A row whose text they change keeps its 2026-10-26
version as ``<id>~s0`` (superseded), as in decisions_pipeline.  ``pa_tost_outcomes`` is superseded for those
outcomes only: it keeps its date, status and text, and its note names the new row (``SUPERSEDED_IN_PART``).

    python -m sagmb.decisions write paper_assets
"""
from __future__ import annotations

DATE = "2026-10-26"
DATE_F1 = "2026-11-20"
SRC = "src/sagmb/paper_assets"

DESIGN = [
    ("pa_number_binding", "Every number and every result-dependent word of the prose is a macro of "
     "paper/sagmb/numbers.tex generated from a CSV of data/sagmb/tables, a PRESPECIFIED constant, an expression of "
     "other macros or a prespecified wording rule; each macro carries a provenance comment, and guards ('require') "
     "fail the build when regenerated values no longer license the wording",
     f"{SRC}/prose_numbers.py (adapted from subproject 24 src/r2/paper_assets/prose_numbers.py)"),
    ("pa_bradley_labels", "Simulation size labels (calibrated / anti-conservative / conservative / unclear) are "
     "computed by prose_numbers.bradley from the band parsed out of PRESPECIFIED shared.bradley_rule, which is "
     "checked against Bradley's liberal criterion [alpha/2, 3 alpha/2] at shared.alpha",
     f"{SRC}/prose_numbers.py bradley_bounds"),
    ("pa_tost_outcomes", "prose_numbers.tost maps two intervals passed by C4 and the margin to the prespecified "
     "outcomes: equivalence is decided on the (1 - 2 alpha) interval (TOST at level alpha) and association on the "
     "(1 - alpha) interval (two-sided test of zero at level alpha, not 2 alpha); equivalent (inside the margin, "
     "includes 0), associated but within the margin (inside, excludes 0), associated (excludes 0, not inside), "
     "inconclusive (includes 0, not inside), not assessable (gate failed); a guard requires the (1 - alpha) "
     "interval to contain the (1 - 2 alpha) one; only this macro may print 'orthogonal'",
     f"{SRC}/prose_numbers.py tost (C4 plan: 90% percentile interval for TOST, 95% for association)"),
    ("pa_literal_numbers", "The checker rejects literal numbers (including leading-dot decimals such as .05) in "
     "paper/sagmb/sec_*.tex, supp_*.tex, supplement.tex (document body), main.tex after the abstract (declarations "
     "and appendices) and the abstract, except: the integers 0-3 inside an inline or display math expression (any "
     "other equation constant needs a MATH_ALLOW entry with its reason; a lone $3$ is a count); years in a date or "
     "an author-year citation context (surname with et al., or surname and year followed directly by a citation "
     "command; any other year needs a YEAR_ALLOW entry); 90/95/99% interval levels; reference and citation "
     "arguments; macro definitions; lengths; and the documented identifier and literal allow-lists",
     f"{SRC}/checker.py"),
    ("pa_forbidden_words", "Forbidden words: scGPT*, foundation model, in silico, ablat*, intervention, causal, "
     "drive/drives/driven/driving/drove ('data-driven' allowed), regulat* as an inferred property (phrases "
     "'regulatory network', 'transcriptional regulator', 'regulatory reference' and reference names allowed), "
     "orthogonal (TOST outcome macro only), variance explained, RNA velocity, and the review-history words "
     "reviewer, referee, revise/revised/revision, previous/earlier version, in response to, we now (allowed only "
     "in the listed declaration phrases of main.tex that describe the AI-assisted plan critique, referee search "
     "and audit of the author's earlier manuscript); intervention, causal, regulat* and RNA velocity are allowed "
     "in an Introduction sentence that cites prior work", f"{SRC}/checker.py FORBIDDEN, WORD_ALLOW"),
    ("pa_sagmb_format", "Checker rules from the SAGMB Instructions: abstract <= 200 words after macro expansion "
     "(an inline-math span or a citation counts as one word), 3-6 keywords, no footnotes, every display equation "
     "numbered with a separator source line before and after (blank, or holding only '%' so that the paragraph "
     "does not break after the display), figures and tables first cited in numerical order, "
     "running head <= 75 characters, corresponding author marked with an asterisk in the author list with an "
     "e-mail, affiliation University of Tuebingen, Germany", f"{SRC}/checker.py"),
    ("pa_greyscale", "Categorical series use five Okabe-Ito colours (blue, vermillion, sky blue, black, yellow) "
     "whose ITU-R 601 grey levels differ pairwise by >= 30 of 255, each with its own marker and dash pattern; "
     "save_figure refuses a figure whose categorical colours are closer in grey level unless a written reason is "
     "given; reference lines are thin dotted black", f"{SRC}/style.py"),
    ("pa_figure_export", "Each figure is written as PDF (LaTeX), TIF (RGB, LZW, 600 dpi, no alpha) and EPS from "
     "the same figure flattened over white (no transparency), byte-reproducible, with an alt-text sidecar of "
     "100-150 characters; figure titles carry no numbers; text >= 6 pt; width <= 16 cm (A4, 2.5 cm margins)",
     f"{SRC}/style.py save_figure"),
    ("pa_reference_lists", "references.tex is the curated master list; main.tex and supplement.tex each input a "
     "list generated from it (references_main.tex, references_supplement.tex) that holds only the entries the "
     "document cites, verbatim and in master order; the checker reports placeholders in the master, entries a "
     "document prints but never cites, citation keys it does not print, and generated lists that are not current",
     f"{SRC}/bibliography.py"),
    ("pa_tables_text", "Tables are booktabs LaTeX generated from the CSVs (never images), with one fixed format "
     "per kind of number, lettered table notes instead of footnotes, a provenance comment with the SHA-256 "
     "prefix of each source CSV, and every printed cell registered for the round-trip tests",
     f"{SRC}/textable.py"),
    ("pa_no_rng", "Plotting and asset code draws no random numbers (a test scans src/sagmb/paper_assets for RNG "
     "imports and calls); strip-plot offsets use a deterministic van der Corput sequence",
     "tests/sagmb/test_paper_assets_style.py"),
]

# 2026-10-26 (S0) versions of rows that DESIGN_F1 restates (kept as <id>~s0, superseded)
SUPERSEDED = [
    ("pa_wording_exactly_one", "A wording macro takes the text of the single case whose condition holds; "
     "overlapping conditions, or no condition and no 'otherwise', are build errors", f"{SRC}/prose_numbers.py"),
]

# rows of DESIGN that a DESIGN_F1 row supersedes for a part of what they cover: id -> (that part, the new row)
SUPERSEDED_IN_PART = {"pa_tost_outcomes": ("the C4 application outcomes", "pa_assoc_outcome_labels")}

DESIGN_F1 = [
    ("pa_wording_exactly_one", "Exactly one text or sentence per outcome. A wording macro takes the text of the "
     "single case whose condition holds; overlapping conditions, or no condition and no 'otherwise', are build "
     "errors. A result slot of the four licensed_sentences keys takes the single sentence whose condition holds: "
     "licensed.guard takes the macro values of one outcome and raises on a missing value, a value outside its "
     "declared domain, a violated joint constraint (also one that applies to no slot), a slot with no or several "
     "true conditions, and a selected sentence that prints NaN, an infinite number, a boolean or 'none'. "
     "licensed.check enumerates this for every slot, on the declared domains of the macros that its conditions "
     "read: a set as declared (a template member by filled instances), an interval at, between and beyond the "
     "literals that the slot compares the macro with, integers for a count, NaN where declared, and macros "
     "compared with each other at shared points; an assignment is admissible when it satisfies every joint "
     "constraint all of whose macros the slot reads. Two passes take their points from the slot's conditions and, "
     "in the second pass, also from those constraints; a slot passes when both passes find exactly one true "
     "condition on every admissible assignment and no selected sentence prints such a value. Conditions are "
     "evaluated as prose_numbers evaluates a wording case, so a comparison with NaN is false",
     f"{SRC}/prose_numbers.py; {SRC}/licensed.py (python -m sagmb.paper_assets.licensed check), written before the "
     "F1 keys; PRESPECIFIED shared.wording_rule names this row for the enumeration; the module states two limits "
     "of the enumeration (an order comparison of a wording macro with a template member; a joint constraint that "
     "names a macro that the slot does not read); tests/sagmb/test_licensed_sentences.py and "
     "tests/sagmb/test_prespecified_f1.py; restates the row of 2026-10-26 (pa_wording_exactly_one~s0), which "
     "covered the wording macros only"),
    ("pa_assoc_outcome_labels", "The labels of the C4 application outcomes are printed from the outcome code that "
     "assoc_app stores, never from the printed intervals: the wording macros wAssocOutcomeCL, wAssocOutcomeCM, "
     "wAssocOutcomeLM and wAssocPartOutcomeCL read the column code of assoc_outcomes.csv (the rows of family "
     "marginal and pairs CL, CM and LM, and the row of family partial and pair CL; 'none' when assoc_app did not "
     "run), and the conditions of the slots of assoc.licensed_sentences select the sentence of each code "
     "(associated, equivalent, associated_within, inconclusive, not_assessable; for the partial pair also "
     "reported_untested). The code is the decision of the Holm-adjusted tests of assoc.decision over the pairs of a "
     "family, which the unadjusted 95% and 90% intervals of one pair, printed next to the label, do not determine. "
     "This row supersedes pa_tost_outcomes for the C4 application outcomes: prose_numbers.tost, which derives an "
     "outcome from two intervals and the margin, prints none of them",
     f"PRESPECIFIED assoc.decision (asks for this row) and assoc.licensed_sentences; {SRC}/licensed.py selects the "
     "sentences; the specifications of the four macros are written with the C4 part of numbers.tex, before any "
     "simulation runs; pa_tost_outcomes stays as the record of prose_numbers.tost"),
]


def _note(row_id: str, note: str) -> str:
    if row_id not in SUPERSEDED_IN_PART:
        return note
    part, new = SUPERSEDED_IN_PART[row_id]
    return f"{note}; superseded for {part} on {DATE_F1} ({new})"


def rows() -> list[dict]:
    out = [dict(id=i, date=DATE, status="module_design", item=it, note=_note(i, n)) for i, it, n in DESIGN]
    out += [dict(id=f"{i}~s0", date=DATE, status="superseded", item=it, note=f"{n}; superseded on {DATE_F1} ({i})")
            for i, it, n in SUPERSEDED]
    out += [dict(id=i, date=DATE_F1, status="module_design", item=it, note=n) for i, it, n in DESIGN_F1]
    return out
