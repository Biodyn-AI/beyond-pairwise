"""Tests of the LaTeX table machinery (sagmb.paper_assets.textable, tables).

* formats (ratios, proportions, p-values, counts, significant digits, percentages) and their inverse;
* escaping and column counting;
* a rendered table is a booktabs ``table`` float with provenance comment (CSV SHA-256 prefix, filter), caption and
  label, no vertical rules, lettered footnotes and the post hoc note under the tabular, and no ``\\footnote``;
* every registered cell round-trips: the CSV cell is re-read independently and formatted again;
* long tables split into ``\\ContinuedFloat`` parts that the checker counts as one table;
* the S0 table builds from the committed decision log, its counts add up, and (if pdflatex is installed) it
  compiles standalone without errors or overfull boxes.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_paper_assets_tables.py``
"""
from __future__ import annotations

import math
import re
import shutil

import pandas as pd
import pytest

from sagmb.paper_assets import checker as K
from sagmb.paper_assets import style as S
from sagmb.paper_assets import tables as T
from sagmb.paper_assets import textable as X


@pytest.fixture
def tables_tmp(tmp_path, monkeypatch):
    tables, paper = tmp_path / "tables", tmp_path / "paper"
    tables.mkdir()
    monkeypatch.setattr(S, "TABLES", tables)
    monkeypatch.setattr(S, "PAPER", paper)
    pd.DataFrame({"method": ["naive_pooled", "cr2", "cwb"], "rate": [0.31234, 0.0491, 0.0532],
                  "rate_lo": [0.28, 0.0402, -0.00004], "rate_hi": [0.34, 0.0583, 0.0631], "n_rep": [2000, 2000, 1000],
                  "p": [3.1e-16, 0.43, 0.0123], "analysis_status": ["prespecified", "prespecified", "post_hoc"]}
                 ).to_csv(tables / "sim_size.csv", index=False)
    return tables, paper


# ----------------------------------------------------------------------------- formats
def test_formats_and_parse():
    assert X.fmt(1.23456, "ratio") == "1.23" and X.fmt(0.0491, "prop") == "0.049"
    assert X.fmt(0.0123456, "p") == r"$1.2\times 10^{-2}$" and X.fmt(1.0, "p") == "1" and X.fmt(0.43, "p") == "0.43"
    assert X.fmt(1234567, "count") == "1{,}234{,}567" and X.fmt(-0.0061, "ratio3") == "$-$0.006"
    assert X.fmt(float("nan"), "ratio") == X.DASH and X.fmt(float("inf"), "count") == r"$\infty$"
    assert X.fmt(0.00996, "sig2") == "0.010" and X.fmt(0.3566, "pct") == "35.7" and X.fmt("a_b", "text") == r"a\_b"
    for kind, x in [("ratio", 0.9587), ("p", 2.4e-3), ("count", 15662.4), ("prop", 0.0435), ("sig2", 7.3e-05),
                    ("pct", 0.3566), ("sci2", 1.8e-46), ("ratio3", -0.0061)]:
        assert math.isfinite(X.parse_number(X.fmt(x, kind)))
    assert X.parse_number(r"$1.2\times 10^{-2}$") == pytest.approx(0.012)


def test_escape_and_ncols():
    assert X.tex("a_b & 50%") == r"a\_b \& 50\%"
    assert X.tex("≥2 ρ") == r"$\geq$2 $\rho$"
    assert X.ncols("@{}lrrp{3cm}c@{}") == 5 and X.ncols(">{\\raggedright}p{2cm}rr") == 3


# ----------------------------------------------------------------------------- rendering
def _example(tables_tmp):
    return X.csv_table(
        "tabS_size", "sim_size.csv",
        [X.Col("method", "Method"), X.Col("rate", "Size", "prop", "r", footnote="Rejection rate at the nominal level."),
         X.Col("n_rep", "Replicates", "count", "r"), X.Col("p", "$p$", "p", "r")],
        caption="Size of the cell-state tests under the null (scenario S0).", query="n_rep >= 1000",
        notes=["Monte Carlo intervals are Wilson intervals."])


def test_csv_table_renders(tables_tmp):
    t = _example(tables_tmp)
    tx = t.tex
    first = tx.splitlines()[0]
    assert first.startswith("% provenance: paper/sagmb/tables/tabS_size.tex") and "data/sagmb/tables/" in first
    assert re.search(r"% +sim_size\.csv \(sha256 [0-9a-f]{12}\): n_rep >= 1000", tx)
    assert tx.count("\\begin{table}") == tx.count("\\end{table}") == 1
    assert "\\caption{Size of the cell-state tests" in tx and "\\label{tab:tabS_size}" in tx
    assert "\\toprule" in tx and "\\midrule" in tx and "\\bottomrule" in tx
    assert "\\begin{tabular}{@{}lrrr@{}}" in tx and "|" not in re.findall(r"\\begin\{tabular\}\{([^\n]*)\}", tx)[0]
    assert "Size\\textsuperscript{a}" in tx and "\\textsuperscript{a}\\,Rejection rate" in tx
    assert "Monte Carlo intervals" in tx and "\\footnote" not in tx.replace("\\footnotesize", "")
    assert "naive\\_pooled & 0.312 & 2{,}000 & $3.1\\times 10^{-16}$ \\\\" in tx
    assert not K.FOOTNOTE_RE.search(tx)


def test_cells_round_trip(tables_tmp):
    tables, _ = tables_tmp
    t = _example(tables_tmp)
    df = pd.read_csv(tables / "sim_size.csv")
    numeric = [c for c in t.cells if c.kind not in X.TEXT_KINDS]
    assert len(numeric) == 9
    for c in t.cells:
        v = df.loc[c.row, c.column]
        assert X.fmt(v, c.kind) == c.text
        assert c.text in t.tex
    for c in numeric:
        assert X.parse_number(c.text) == pytest.approx(float(df.loc[c.row, c.column]), rel=0.01, abs=1e-3)


def test_table_details(tables_tmp):
    t = X.Table("tab_detail", "Detail.")
    df = t.read("sim_size.csv")
    r = X.first_row(df, method="cwb")
    ci = t.ci(r, "rate_lo", "rate_hi", "prop")
    assert ci == "[$-$0.000, 0.063]"                    # a negative bound printed as zero keeps its sign
    mark = t.ph_if(X.is_posthoc_row(r))
    t.render("@{}lc@{}", ["Method & Interval"], [[X.tex(r["method"]) + mark, ci], ("midrule",), ["x", "y"]])
    assert X.POSTHOC_NOTE in t.tex and X.DAG in t.tex
    with pytest.raises(ValueError, match="spans"):
        t.render("@{}lc@{}", ["a & b"], [["only one"]])
    with pytest.raises(ValueError, match="vertical"):
        t.render("l|c", ["a & b"], [["x", "y"]])
    with pytest.raises(ValueError, match="LaTeX-safe"):
        X.Table("tab_bad", "50% of cells")
    with pytest.raises(ValueError, match="tab:"):
        X.Table("tab_bad", "Fine.", label="fig:x")


def test_split_tables_are_one_float_for_the_checker(tables_tmp):
    t = X.Table("tab_long", "Long.")
    body = [[str(i), "x"] for i in range(30)]
    src = X.render_split(t, "@{}ll@{}", ["a & b"], body, max_lines=12)
    assert src.count("\\begin{table}") == 3 and src.count("\\ContinuedFloat") == 2
    assert "\\label{tab:tab_long-b}" in src and src.count("% provenance") == 1
    lines = [K.SrcLine("t.tex", i + 1, ln) for i, ln in enumerate(src.split("\n"))]
    lines.append(K.SrcLine("s.tex", 1, "See \\cref{tab:tab_long}."))
    assert K.scan_float_order(lines) == []


def test_write(tables_tmp):
    _, paper = tables_tmp
    t = _example(tables_tmp)
    p = t.write()
    assert p == paper / "tables" / "tabS_size.tex" and p.read_text() == t.tex


# ----------------------------------------------------------------------------- S0 table
def test_s0_table_from_the_decision_log():
    built = T.build(write=False)
    assert set(built) == set(T.REGISTRY) and "tabS_decision_status" in built
    t = built["tabS_decision_status"]
    log = pd.read_csv(S.TABLES / "analysis_decisions.csv", keep_default_na=False)
    derived = [c for c in t.cells if c.derived]
    assert len(derived) == len(T.STATUS_MEANING) + 1
    assert [c.value for c in derived[:-1]] == [float((log["status"] == s).sum()) for s, _ in T.STATUS_MEANING]
    assert derived[-1].value == len(log) == sum(c.value for c in derived[:-1])
    from sagmb import decisions
    assert {s for s, _ in T.STATUS_MEANING} == decisions.STATUSES


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex not installed")
def test_tables_compile_standalone():
    built = T.build(write=False)
    res = X.compile_problems({n: t.tex for n, t in built.items()}, timeout=300)
    assert res and all(v == [] for v in res.values()), res
