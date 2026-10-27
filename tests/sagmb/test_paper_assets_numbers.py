"""Tests of the number and wording macros (sagmb.paper_assets.prose_numbers, prose_numbers_spec, numbers_*).

* the committed specification evaluates without error against ``PRESPECIFIED`` and the decision log, names are
  letters only and unique, every guard holds, and ``paper/sagmb/numbers.tex`` is current with one provenance
  comment per macro;
* CSV-backed values are re-read independently with pandas; constants equal ``PRESPECIFIED``;
* sources (csv query/agg/regex/scale, PRESPECIFIED paths, json, code), formats, guards and their failure
  reports, wording macros (exactly one case), the Bradley and TOST rules on hand-made intervals;
* the build writes ``numbers.tex`` and the binding audit with use sites, ``--check`` detects a stale file, and a
  specification error or a literal number in the prose fails the build.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_paper_assets_numbers.py``
"""
from __future__ import annotations

import json
import math
import re

import pandas as pd
import pytest

from sagmb import common
from sagmb.paper_assets import prose_numbers as PN
from sagmb.paper_assets import prose_numbers_spec as SPEC
from sagmb.paper_assets import style as S

Num = PN.Num


@pytest.fixture(scope="module")
def specs():
    return PN.evaluate(SPEC.specs())


@pytest.fixture
def paper_tmp(tmp_path, monkeypatch):
    """Paper, tables and reports directories in a temporary folder."""
    paper, tables, reports = tmp_path / "paper", tmp_path / "tables", tmp_path / "reports"
    paper.mkdir()
    tables.mkdir()
    monkeypatch.setattr(S, "PAPER", paper)
    monkeypatch.setattr(S, "TABLES", tables)
    monkeypatch.setattr(S, "REPORTS", reports)
    sim = pd.DataFrame({"method": ["naive", "naive", "cr2"], "scenario": ["s0", "s1", "s0"],
                        "rate": [0.12, 0.31, 0.049], "rate_lo": [0.10, 0.28, 0.040], "rate_hi": [0.14, 0.34, 0.058],
                        "label": ["log(1.10)", "x", "y"],
                        "analysis_status": ["prespecified", "prespecified", "post_hoc"]})
    sim.to_csv(tables / "sim.csv", index=False)
    return paper, tables, reports


# ----------------------------------------------------------------------------- committed specification
def test_committed_specs_evaluate(specs):
    assert PN.validate_names(specs) == []
    assert [f"{n.name}: {n.error}" for n in specs if n.error] == []
    assert PN.check_requires(specs) == []
    assert PN.wording_problems(specs) == []
    for n in specs:
        assert sum(x is not None for x in (n.csv, n.const, n.expr, n.cases)) == 1, n.name
        assert re.fullmatch(r"[nw][A-Z][A-Za-z]*", n.name)
    assert sum(bool(n.require) for n in specs) >= 5


def test_constants_match_prespecified(specs):
    sh = common.PRESPECIFIED["shared"]
    by = {n.name: n for n in specs}
    assert by["nSeed"].tex == str(sh["seed"])
    assert by["nBlockMinCells"].raw == sh["block_min_cells"] and by["nBlockCap"].raw == sh["block_cap"]
    assert by["nAlpha"].raw == sh["alpha"]
    assert by["nMarginCond"].raw == sh["margins"]["cond_m_fisher_z"]
    delta = eval(sh["margins"]["motifs_delta_log_ratio"], {"log": math.log})  # noqa: S307 - "log(1.10)"
    assert math.isclose(math.log(by["nMarginMotifRatio"].raw), delta)
    assert (by["nBradleyLo"].raw, by["nBradleyHi"].raw) == PN.bradley_bounds()
    assert by["nSharedKeys"].raw == len(sh) == by["nSharedKeysSpec"].raw


def test_shared_key_count_spans_every_module_with_shared_rows(specs):
    """nSharedKeys counts the current pre.shared rows of s0, s1 and g1 (gate G1); replaced rows are superseded."""
    log = pd.read_csv(S.TABLES / "analysis_decisions.csv", keep_default_na=False)
    cur = log[(log["status"] == "prespecified") & log["id"].str.startswith("pre.shared.")]
    assert {"s0", "s1", "g1"} <= set(cur["module"])
    assert sorted(cur["id"]) == sorted(f"pre.shared.{k}" for k in common.PRESPECIFIED["shared"])
    assert {n.name: n for n in specs}["nSharedKeys"].raw == len(cur)


def test_csv_values_reread_independently(specs):
    raw = {n.name: n.raw for n in specs}
    for n in specs:
        if not n.csv:
            continue
        df = pd.read_csv(S.TABLES / n.csv)
        q = re.sub(r"\{([nw][A-Za-z]+)\}", lambda m: repr(raw[m.group(1)]), n.query) if n.query else None
        sel = df.query(q, engine="python") if q else df
        x = len(sel) if n.agg == "count" else sel[n.col].iloc[0] if n.agg is None else getattr(sel[n.col], n.agg)()
        assert x == n.raw, n.name
        assert PN.fmt_tex(x, n.fmt) == n.tex, n.name


def test_numbers_tex_current(specs):
    assert PN.numbers_tex().exists(), "run: python -m sagmb.make_paper_assets numbers"
    assert PN.numbers_tex().read_text() == PN.render(specs), "run: python -m sagmb.make_paper_assets numbers"


def test_every_macro_has_a_provenance_comment(specs):
    lines = PN.render(specs).split("\n")
    n_def = 0
    for i, ln in enumerate(lines):
        if ln.startswith("\\newcommand"):
            n_def += 1
            assert lines[i - 1].startswith("% ") and len(lines[i - 1]) > 10, ln
    assert n_def == len(specs)


# ----------------------------------------------------------------------------- formats
def test_formats():
    f = PN.fmt_tex
    assert f(-0.0081, "r3") == r"\ensuremath{-0.008}"
    assert f(1.8e-46, "e2") == r"\ensuremath{1.8\times10^{-46}}"
    assert f(1e-6, "pow10") == r"\ensuremath{10^{-6}}"
    assert f(0.946, "floor2") == "0.94" and f(0.0024, "ceil3") == "0.003" and f(0.95, "floor2") == "0.95"
    assert f(1234567, "int") == "1{,}234{,}567" and f(20261026, "plain") == "20261026"
    assert f(19005, "approx1") == "20{,}000" and f(0.04937, "approx2") == "0.049"
    # no "-0.00" for a negative value that rounds to zero; no Python exponent notation in LaTeX
    assert f(-0.001, "r2") == "0.00" and f(-0.0, "r2") == "0.00" and f(-0.004, "floor2") == r"\ensuremath{-0.01}"
    assert f(-0.004, "ceil2") == "0.00" and f(-0.00001, "pct1") == "0.0" and f(-0.4, "r0") == "0"
    assert f(1.234e-05, "approx2") == r"\ensuremath{1.2\times10^{-5}}" and f(-0.00042, "approx1") == \
        r"\ensuremath{-4\times10^{-4}}"
    assert f(0.0012, "approx2") == "0.0012" and f(123.45678, "approx8") == "123.45678" and f(0.5, "approx2") == "0.5"
    assert f(9.96, "approx2") == "10" and f(-0.0496, "approx2") == r"\ensuremath{-0.05}"
    assert f(12, "word") == "twelve" and f(3, "Word") == "Three" and f(6, "ord") == "sixth"
    assert f(2.0, "fold") == "twofold" and f(0.5, "frac") == "half"
    assert f(0.4542, "pct0") == "45" and f(0.0712, "sig2") == "0.071"
    assert f("a_b & 5%", "str") == r"a\_b \& 5\%"
    for bad, kind in ((2.5, "word"), (float("nan"), "r2"), (2.5, "int"), (True, "int"), ("x", "r2"), (3, "zz9")):
        with pytest.raises(ValueError):
            f(bad, kind)


# ----------------------------------------------------------------------------- sources
def test_csv_sources(paper_tmp):
    specs = PN.evaluate([
        Num("nNaiveMax", csv="sim.csv", query="method == 'naive'", col="rate", agg="max", fmt="r2"),
        Num("nNaiveN", csv="sim.csv", query="method == 'naive'", col="rate", agg="count", fmt="word"),
        Num("nCrRate", csv="sim.csv", query="method == 'cr2'", col="rate", fmt="r3"),
        Num("nAbove", csv="sim.csv", query="rate > {nCrRate}", col="rate", agg="count", fmt="int"),
        Num("nRatio", csv="sim.csv", query="scenario == 's0' and method == 'naive'", col="label", fmt="r2",
            regex=r"log\(([0-9.]+)\)"),
        Num("nPct", csv="sim.csv", query="method == 'cr2'", col="rate", fmt="r1", scale=100),
        Num("nAmbiguous", csv="sim.csv", query="method == 'naive'", col="rate", fmt="r2"),
        Num("nNone", csv="sim.csv", query="method == 'zzz'", col="rate", fmt="r2"),
        Num("nNoCol", csv="sim.csv", query=None, col="zzz", fmt="r2", agg="max"),
    ])
    by = {n.name: n for n in specs}
    assert by["nNaiveMax"].tex == "0.31" and by["nNaiveN"].tex == "two" and by["nCrRate"].tex == "0.049"
    assert by["nAbove"].tex == "2" and by["nRatio"].tex == "1.10" and by["nPct"].tex == "4.9"
    assert by["nCrRate"].status == "post_hoc" and by["nNaiveMax"].status == ""
    assert "ambiguous" in by["nAmbiguous"].error and "no rows" in by["nNone"].error
    assert "column" in by["nNoCol"].error
    assert "sim.csv | method == 'naive' | rate | max" == by["nNaiveMax"].source


def test_constant_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "REPO", tmp_path)
    (tmp_path / "cfg.json").write_text(json.dumps({"grid": {"k": [5, 10, 20]}}))
    (tmp_path / "mod.py").write_text("B_REPS: int = 2000\nNAME = 'x'\n")
    specs = PN.evaluate([
        Num("nMargin", const="PRESPECIFIED:shared.margins.cond_m_fisher_z", fmt="r1"),
        Num("nFirstSens", const="PRESPECIFIED:shared.state_sensitivities[0]", fmt="str"),
        Num("nLevels", const="PRESPECIFIED:shared.nested_levels", fmt="int", agg="len"),
        Num("nKmax", const="json:cfg.json:grid.k[2]", fmt="int"),
        Num("nReps", const="code:mod.py:B_REPS", fmt="int"),
        Num("nBad", const="PRESPECIFIED:shared.nokey", fmt="int"),
        Num("nBadAgg", const="PRESPECIFIED:shared.alpha", fmt="int", agg="max"),
    ])
    by = {n.name: n for n in specs}
    assert by["nMargin"].tex == "0.1" and by["nLevels"].tex == "4" and by["nKmax"].tex == "20"
    assert by["nReps"].tex == "2{,}000" and by["nFirstSens"].tex.startswith("manually\\_annotated")
    assert by["nBad"].error and "agg='len'" in by["nBadAgg"].error


def test_expressions_see_only_earlier_macros():
    specs = PN.evaluate([Num("nA", expr="2", fmt="int"), Num("nB", expr="{nA} * 3 + {nC}", fmt="int"),
                         Num("nC", expr="sqrt(16) + log(1)", fmt="int"), Num("nD", expr="{nA} / {nC}", fmt="r2")])
    by = {n.name: n for n in specs}
    assert "later macros ['nC']" in by["nB"].error and by["nC"].tex == "4" and by["nD"].tex == "0.50"
    assert "exactly one source" in PN.evaluate([Num("nE", expr="1", const="PRESPECIFIED:shared.seed")])[0].error


def test_names_are_validated():
    specs = PN.evaluate([Num("nGood", expr="1", fmt="int"), Num("nBad1", expr="1", fmt="int"),
                         Num("nGood", expr="2", fmt="int"), Num("nLeftarrow", expr="1", fmt="int"),
                         Num("wNumber", expr="1", fmt="int"), Num("nWording", cases=[("1 == 1", "x")])])
    errs = PN.validate_names(specs)
    assert len(errs) == 5
    assert any("nBad1" in e for e in errs) and any("twice" in e for e in errs) and any("amssymb" in e for e in errs)
    assert sum("start with 'w'" in e for e in errs) == 2


# ----------------------------------------------------------------------------- guards and wording
def test_guard_failure_is_reported():
    specs = PN.evaluate([Num("nAa", expr="1", fmt="int"),
                         Num("nBb", expr="2", fmt="int", require="{nAa} == {nBb}", require_note="'all'"),
                         Num("nCc", expr="3", fmt="int", require="{nZz} > 0", require_note="unknown macro")])
    errs = PN.check_requires(specs)
    assert len(errs) == 2
    assert "nBb" in errs[0] and "FALSE" in errs[0] and "'all'" in errs[0] and "nAa=1" in errs[0]
    assert "nCc" in errs[1] and "nZz" in errs[1]
    assert PN.render(specs).count("requires (") == 2


def test_wording_cases_exactly_one():
    specs = PN.evaluate([
        Num("nRate", expr="0.03", fmt="r2"),
        Num("wOne", cases=[("{nRate} < 0.05", "below"), ("{nRate} >= 0.05", "above")]),
        Num("wOverlap", cases=[("{nRate} < 0.05", "a"), ("{nRate} < 0.1", "b")]),
        Num("wNone", cases=[("{nRate} > 1", "a")]),
        Num("wElse", cases=[("{nRate} > 1", "a")], otherwise="else"),
        Num("wOfWord", cases=[("{wOne} == 'below'", "chained")]),
    ])
    by = {n.name: n for n in specs}
    assert by["wOne"].tex == "below" and by["wOne"].chosen == "{nRate} < 0.05"
    assert "overlapping" in by["wOverlap"].error and "otherwise" in by["wNone"].error
    assert by["wElse"].tex == "else" and by["wElse"].chosen == "otherwise" and by["wOfWord"].tex == "chained"
    rendered = PN.render(specs)
    assert "%   case: {nRate} < 0.05 -> below" in rendered and "% wording: otherwise" in rendered


@pytest.mark.parametrize("lo,hi,label", [(0.030, 0.070, "calibrated"), (0.025, 0.075, "calibrated"),
                                         (0.080, 0.120, "anti-conservative"), (0.005, 0.020, "conservative"),
                                         (0.060, 0.090, "of unclear calibration"),
                                         (0.010, 0.040, "of unclear calibration")])
def test_bradley_rule(lo, hi, label):
    specs = PN.evaluate([Num("nLo", expr=repr(lo), fmt="r3"), Num("nHi", expr=repr(hi), fmt="r3"),
                         PN.bradley("wSize", "nLo", "nHi")])
    assert specs[2].error == "" and specs[2].tex == label
    assert PN.check_requires(specs) == []


def test_bradley_bounds_follow_prespecified(monkeypatch):
    assert PN.bradley_bounds() == (0.025, 0.075)
    sh = dict(common.PRESPECIFIED["shared"])
    sh["bradley_rule"] = sh["bradley_rule"].replace("> 0.075", "> 0.08")
    monkeypatch.setitem(common.PRESPECIFIED, "shared", sh)
    with pytest.raises(ValueError, match="clauses"):
        PN.bradley_bounds()
    sh["bradley_rule"] = ("calibrated if the Monte Carlo 95% CI lies in [0.02, 0.08]; anti-conservative if its "
                          "lower limit > 0.08; conservative if its upper limit < 0.02; unclear otherwise")
    with pytest.raises(ValueError, match="alpha"):
        PN.bradley_bounds()


def _tost_specs(lo, hi, alo, ahi, gate=1, delta="PRESPECIFIED:shared.margins.assoc_Delta_rho"):
    """(1 - 2 alpha) interval [lo, hi], (1 - alpha) interval [alo, ahi], margin, gate and the TOST macro."""
    return PN.evaluate([Num("nLo", expr=repr(lo), fmt="r2"), Num("nHi", expr=repr(hi), fmt="r2"),
                        Num("nAssocLo", expr=repr(alo), fmt="r2"), Num("nAssocHi", expr=repr(ahi), fmt="r2"),
                        Num("nDelta", const=delta, fmt="r1"), Num("nGate", expr=str(gate), fmt="int"),
                        PN.tost("wAssoc", "nLo", "nHi", "nDelta", assoc_lo="nAssocLo", assoc_hi="nAssocHi",
                                assessable="nGate")])


@pytest.mark.parametrize("lo,hi,alo,ahi,gate,label", [
    (-0.10, 0.15, -0.13, 0.18, 1, "equivalent within the margin"),
    (0.05, 0.15, 0.03, 0.17, 1, "associated but within the margin"),
    (0.10, 0.40, 0.05, 0.45, 1, "associated"), (-0.30, 0.10, -0.35, 0.15, 1, "inconclusive"),
    (-0.10, 0.15, -0.13, 0.18, 0, "not assessable"), (-0.25, -0.21, -0.26, -0.20, 1, "associated"),
    # the (1 - 2 alpha) interval excludes 0 but the (1 - alpha) interval does not: not associated at level alpha
    (0.01, 0.15, -0.01, 0.17, 1, "equivalent within the margin"), (0.01, 0.30, -0.02, 0.33, 1, "inconclusive")])
def test_tost_outcomes(lo, hi, alo, ahi, gate, label):
    specs = _tost_specs(lo, hi, alo, ahi, gate)
    assert specs[-1].error == "" and specs[-1].tex == label
    assert PN.check_requires(specs) == []


def test_tost_guard_needs_nested_intervals():
    specs = _tost_specs(-0.10, 0.15, -0.05, 0.12)              # the (1 - alpha) interval inside the (1 - 2 alpha) one
    (err,) = PN.check_requires(specs)
    assert err.startswith("wAssoc") and "nested" in err and "FALSE" in err
    with pytest.raises(TypeError):
        PN.tost("wAssoc", "nLo", "nHi", "nDelta")             # the association interval is required


def test_only_tost_may_say_orthogonal():
    t = PN.tost("wAssoc", "nLo", "nHi", "nDelta", assoc_lo="nLo", assoc_hi="nHi",
                texts={"equivalent": "orthogonal within the margin"})
    other = Num("wOther", cases=[("1 == 1", "orthogonal properties")])
    specs = PN.evaluate([Num("nLo", expr="-0.1", fmt="r2"), Num("nHi", expr="0.1", fmt="r2"),
                         Num("nDelta", expr="0.2", fmt="r1"), t, other])
    errs = PN.wording_problems(specs)
    assert len(errs) == 1 and errs[0].startswith("wOther") and "orthogonal" in errs[0]
    assert "[allow: orthogonal]" in PN.render(specs)
    bad = PN.evaluate([Num("wX", cases=[("1 == 1", "50% of {x")])])
    assert len(PN.wording_problems(bad)) == 2              # unescaped %, unbalanced braces


# ----------------------------------------------------------------------------- build
def _tmp_specs():
    return [Num("nCrRate", csv="sim.csv", query="method == 'cr2'", col="rate", fmt="r3", note="CR2 size"),
            Num("nCrLo", csv="sim.csv", query="method == 'cr2'", col="rate_lo", fmt="r3", helper=True),
            Num("nCrHi", csv="sim.csv", query="method == 'cr2'", col="rate_hi", fmt="r3", helper=True),
            PN.bradley("wCrSize", "nCrLo", "nCrHi")]


def test_build_writes_numbers_and_audit(paper_tmp, capsys):
    paper, _, reports = paper_tmp
    (paper / "sec_results.tex").write_text("The CR2 test is \\wCrSize{} (size \\nCrRate{}).\n")
    assert PN.build(specs=_tmp_specs(), verbose=False) == 0
    tex = (paper / "numbers.tex").read_text()
    assert "\\newcommand{\\nCrRate}{0.049}" in tex and "\\newcommand{\\wCrSize}{calibrated}" in tex
    a = pd.read_csv(reports / "binding_number_audit.csv", keep_default_na=False)
    assert list(a["macro"]) == ["\\nCrRate", "\\nCrLo", "\\nCrHi", "\\wCrSize"]
    assert a.set_index("macro").loc["\\nCrRate", "used_in"] == "sec_results.tex:1"
    assert a.set_index("macro").loc["\\nCrRate", "source"] == "sim.csv | method == 'cr2' | rate"
    assert a.set_index("macro").loc["\\nCrRate", "analysis_status"] == "post_hoc"
    assert {"macro", "value", "source", "used_in", "require", "helper"} <= set(a.columns)
    # check mode: current -> 0; stale -> 1; nothing written
    assert PN.build(specs=_tmp_specs(), check_only=True, verbose=False) == 0
    (paper / "numbers.tex").write_text(tex.replace("{0.049}", "{0.050}"))
    assert PN.build(specs=_tmp_specs(), check_only=True, verbose=False) == 1
    assert "not current" in capsys.readouterr().out
    assert "{0.050}" in (paper / "numbers.tex").read_text()


def test_build_fails_on_spec_error_and_literal_numbers(paper_tmp, capsys):
    paper, _, _ = paper_tmp
    (paper / "sec_results.tex").write_text("The CR2 test is \\wCrSize{} (size \\nCrRate{}).\n")
    bad = _tmp_specs() + [Num("nBroken", csv="sim.csv", query="method == 'zzz'", col="rate")]
    assert PN.build(specs=bad, verbose=False) == 1
    assert not (paper / "numbers.tex").exists()                 # nothing written on a specification error
    assert "nBroken" in capsys.readouterr().out
    (paper / "sec_results.tex").write_text("The CR2 test is \\wCrSize{} (size \\nCrRate{}, 4000 replicates).\n")
    assert PN.build(specs=_tmp_specs(), verbose=False) == 1
    assert "literal-number" in capsys.readouterr().out
    assert (paper / "numbers.tex").exists()                     # written: the specification itself is fine
