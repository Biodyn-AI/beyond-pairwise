"""Decision-log rows of the paper-assets machinery (module ``paper_assets``): implementation choices of the number
binding, the manuscript checker, the tables and the figure export that do not depend on any result.

    python -m sagmb.decisions write paper_assets      # once ``paper_assets`` is listed in decisions.ROW_MODULES
"""
from __future__ import annotations

DATE = "2026-10-26"
SRC = "src/sagmb/paper_assets"

DESIGN = [
    ("pa_number_binding", "Every number and every result-dependent word of the prose is a macro of "
     "paper/sagmb/numbers.tex generated from a CSV of data/sagmb/tables, a PRESPECIFIED constant, an expression of "
     "other macros or a prespecified wording rule; each macro carries a provenance comment, and guards ('require') "
     "fail the build when regenerated values no longer license the wording",
     f"{SRC}/prose_numbers.py (adapted from subproject 24 src/r2/paper_assets/prose_numbers.py)"),
    ("pa_wording_exactly_one", "A wording macro takes the text of the single case whose condition holds; "
     "overlapping conditions, or no condition and no 'otherwise', are build errors", f"{SRC}/prose_numbers.py"),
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


def rows() -> list[dict]:
    return [dict(id=i, date=DATE, status="module_design", item=it, note=n) for i, it, n in DESIGN]
