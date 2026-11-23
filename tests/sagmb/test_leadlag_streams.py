"""Tests of the application stream labels of C2 (``sagmb.leadlag.streams``).

* every label template of ``leadlag.streams`` and of the stream sentences of ``shared.streams``,
  ``leadlag.gene_split`` and ``leadlag.placebo_orderings``: the template must stand in the key text, and the label
  built here must equal the template with its placeholders filled by hand;
* the analysis names that ``leadlag.streams`` gives as examples, and the tokens of windows and bandwidths;
* the labels in use since the pseudotime stage against the strings that ``sagmb.leadlag.pseudotime`` writes;
* the widths of the indices and the refused parts; distinct draws have distinct labels and seeds.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_leadlag_streams.py``
"""
from __future__ import annotations

import json

import pytest

from sagmb import common
from sagmb.common import PRESPECIFIED as P
from sagmb.leadlag import pseudotime
from sagmb.leadlag import streams as S

LL = "B_plasma"
FILL = {"<lineage>": LL, "<analysis>": "e2.u", "<ordering>": "two_group07", "<kkk>": "042", "<jjjj>": "0020",
        "<unit>": "halves", "<file>": "T_cell", "<kind>": "donor", "<iii>": "007", "<jj>": "07",
        "<donor|cell>": "cell"}

# (section, key, the template as the key prints it, the label built here)
TEMPLATES = [
    ("leadlag", "streams", "leadlag.controls.<lineage>.<analysis>", S.controls(LL, "e2.u")),
    ("leadlag", "streams", "leadlag.decoys.<lineage>.<analysis>", S.decoys(LL, S.analysis("e2"))),
    ("leadlag", "streams", "leadlag.m10.<lineage>.<analysis>", S.m10(LL, "e2.u")),
    ("leadlag", "streams", "leadlag.m10_boot.<lineage>.<analysis>", S.m10_boot(LL, "e2.u")),
    ("leadlag", "streams", "leadlag.m10_pool_boot.<analysis>", S.m10_pool_boot("e2.u")),
    ("leadlag", "streams", "leadlag.m1.<lineage>.<ordering>", S.m1(LL, S.two_group_ordering(7))),
    ("leadlag", "streams", "leadlag.m3.<lineage>.<ordering>", S.m3(LL, "two_group07")),
    ("leadlag", "streams", "leadlag.m13.<lineage>.<ordering>", S.m13(LL, "two_group07")),
    ("leadlag", "streams", "leadlag.m4.<lineage>", S.m4(LL)),
    ("leadlag", "streams", "leadlag.m5z.<lineage>", S.m5z(LL)),
    ("leadlag", "streams", "leadlag.m6.<lineage>", S.m6(LL)),
    ("leadlag", "streams", "leadlag.m11.<lineage>", S.m11(LL)),
    ("leadlag", "streams", "leadlag.m11_pairs.<lineage>", S.m11_pairs(LL)),
    ("leadlag", "streams", "leadlag.m12.<lineage>", S.m12(LL)),
    ("leadlag", "streams", "leadlag.placebo_expected.<lineage>.<kkk>", S.placebo_expected(LL, 42)),
    ("leadlag", "streams", "leadlag.placebo_two_group_app.<lineage>.<jjjj>", S.placebo_two_group_app(LL, 20)),
    ("leadlag", "streams", "leadlag.count_split.<lineage>", S.count_split(LL)),
    ("leadlag", "streams", "leadlag.app_timing.<lineage>.<unit>", S.app_timing(LL, "halves")),
    ("leadlag", "streams", "leadlag.m10u.<file>", S.m10u("T_cell")),
    ("leadlag", "matching", "leadlag.controls.<lineage>.<analysis>", S.controls(LL, S.analysis("e2", S.U))),
    ("leadlag", "m10", "leadlag.m10_boot.<lineage>.<analysis>", S.m10_boot(LL, "e2.u")),
    ("leadlag", "secondary_estimands", "leadlag.m12.<lineage>", S.method("M12", LL)),
    ("leadlag", "secondary_estimands", "leadlag.m11_pairs.<lineage>", S.m11_pairs(LL)),
    ("leadlag", "placebo_details", "leadlag.placebo_expected.<lineage>.<kkk>", S.placebo_expected(LL, 42)),
    ("leadlag", "sensitivities", "leadlag.count_split.<lineage>", S.count_split(LL)),
    ("shared", "streams", "leadlag.gene_split.<lineage>", S.gene_split(LL)),
    ("shared", "streams", "leadlag.halves.<lineage>.<donor|cell>", S.halves(LL, "cell")),
    ("shared", "streams", "leadlag.half_root.<lineage>.<kind>.h<iii>", S.half_root(LL, "donor", 7)),
    ("shared", "streams", "leadlag.placebo.<lineage>.proj<jj>", S.placebo(LL, 7)),
    ("leadlag", "gene_split", "leadlag.gene_split.<lineage>", S.gene_split(LL)),
    ("leadlag", "half_samples", "leadlag.half_root.<lineage>.<kind>.h<iii>", S.half_root(LL, "donor", 7)),
    ("leadlag", "placebo_orderings", "leadlag.placebo_two_group.<lineage>.<jj>", S.placebo_two_group(LL, 7)),
    ("leadlag", "placebo_orderings", "leadlag.placebo_two_group.<lineage>.<jj>.<kind>.h<iii>",
     S.placebo_two_group(LL, 7, "donor", 7)),
]


def text(section: str, key: str) -> str:
    v = P[section][key]
    return v if isinstance(v, str) else json.dumps(v)


@pytest.mark.parametrize("section, key, template, built", TEMPLATES)
def test_label_templates_of_the_keys(section, key, template, built):
    assert template in text(section, key)
    filled = template
    for placeholder, value in FILL.items():
        filled = filled.replace(placeholder, value)
    assert "<" not in filled and built == filled


def test_every_template_of_the_stream_key_has_a_function():
    """The label templates that ``leadlag.streams`` prints are exactly those tested above for that key."""
    key = text("leadlag", "streams")
    printed = set()
    for word in key.replace(",", " ").replace("(", " ").replace(")", " ").split():
        word = word.rstrip(".;:")
        if word.startswith("leadlag.") and "<" in word:
            printed.add(word)
    assert printed == {t for s, k, t, _ in TEMPLATES if (s, k) == ("leadlag", "streams")} and len(printed) == 19


def test_optional_half_suffix_of_the_two_group_stream():
    assert "leadlag.placebo_two_group.<lineage>.<jj>[.<kind>.h<iii>]" in text("shared", "streams")
    assert S.placebo_two_group("mono_macro", 0) == "leadlag.placebo_two_group.mono_macro.00"
    assert S.placebo_two_group("mono_macro", 19, "cell", 199) == "leadlag.placebo_two_group.mono_macro.19.cell.h199"
    for bad in ((0, "donor", None), (0, None, 3)):
        with pytest.raises(ValueError):
            S.placebo_two_group("mono_macro", *bad)


def test_labels_in_use_since_the_pseudotime_stage_are_unchanged():
    """The strings that the pseudotime stage wrote: its function, its f-strings and the seed label of its key."""
    assert "The existing streams (gene_split, half_root, halves, placebo, placebo_two_group) are unchanged" in text(
        "leadlag", "streams")
    for lineage in P["leadlag"]["lineages"]:
        assert S.gene_split(lineage) == P["leadlag"]["gene_split"]["seed_label"].replace("<lineage>", lineage)
        for j in (0, 7, 19):
            assert S.placebo_two_group(lineage, j) == pseudotime.two_group_label(lineage, j)
            assert S.placebo(lineage, j) == f"leadlag.placebo.{lineage}.proj{j:02d}"
            for kind in S.KINDS:
                for half in (0, 42, 199):
                    assert S.placebo_two_group(lineage, j, kind, half) == pseudotime.two_group_label(
                        lineage, j, kind, half)
                    assert S.half_root(lineage, kind, half) == f"leadlag.half_root.{lineage}.{kind}.h{half:03d}"
        assert [S.halves(lineage, k) for k in S.KINDS] == [f"leadlag.halves.{lineage}.donor",
                                                           f"leadlag.halves.{lineage}.cell"]
    source = open(pseudotime.__file__, encoding="utf-8").read()       # the f-strings compared above
    for written in ('f"leadlag.placebo.{lineage}.proj{j:02d}"', 'f"leadlag.halves.{lineage}.donor"',
                    'f"leadlag.halves.{lineage}.cell"',
                    "f\"leadlag.half_root.{lineage}.{kind}.h{r['half_id']:03d}\""):
        assert written in source


def test_analysis_names_and_tokens():
    examples = "e2.u, e2.two_group07, literature.u, dorothea_ab.u, core_h0025.u, e2_halfrise.u"
    assert examples in text("leadlag", "streams")
    built = [S.analysis("e2"), S.analysis("e2", S.two_group_ordering(7)), S.analysis("literature"),
             S.analysis("dorothea_ab", "u"), S.analysis("core_" + S.bandwidth_token(0.025)),
             S.analysis("e2_halfrise")]
    assert built == examples.split(", ")
    assert [S.window_token(v) for v in (0.05, 0.10, 0.20)] == ["L005", "L010", "L020"]
    assert [S.bandwidth_token(v) for v in (0.025, 0.05, 0.10)] == ["h0025", "h005", "h010"]
    assert S.WINDOWS == (0.05, 0.1, 0.2) and S.BANDWIDTHS == (0.025, 0.05, 0.1)
    assert [S.window_of(S.window_token(v)) for v in S.WINDOWS] == list(S.WINDOWS)
    assert [S.bandwidth_of(S.bandwidth_token(v)) for v in S.BANDWIDTHS] == list(S.BANDWIDTHS)
    assert S.window_token(0.1 + 1e-15) == "L010" and S.half_token(7) == "h007" and S.half_token(199) == "h199"
    for fn, bad in ((S.window_token, 0.15), (S.window_token, 0.025), (S.bandwidth_token, 0.2),
                    (S.window_of, "L015"), (S.bandwidth_of, "L005"), (S.window_of, "h005")):
        with pytest.raises(ValueError):
            fn(bad)


def test_index_widths_and_ranges_of_the_keys():
    assert "(half id zero-padded to 3 digits)" in text("leadlag", "half_samples")
    assert "j zero-padded to 2 digits" in text("leadlag", "placebo_orderings")
    assert "j = 0020..0999" in text("leadlag", "placebo_details")
    assert "100 within-group reorderings" in text("leadlag", "placebo_details")
    assert S.placebo_two_group_app(LL, 999) == "leadlag.placebo_two_group_app.B_plasma.0999"
    assert S.placebo_expected(LL, 0).endswith(".000") and S.placebo_expected(LL, 99).endswith(".099")
    assert S.half_root("AT2_AT1", "cell", 0) == "leadlag.half_root.AT2_AT1.cell.h000"
    assert S.padded(5, 4) == "0005" and S.padded(1234, 4) == "1234"
    for call in (lambda: S.half_root(LL, "donor", 1000), lambda: S.placebo(LL, 100), lambda: S.placebo(LL, -1),
                 lambda: S.placebo_two_group(LL, 100), lambda: S.placebo_expected(LL, 1000),
                 lambda: S.placebo_two_group_app(LL, 10000), lambda: S.two_group_ordering(100),
                 lambda: S.padded(True, 2), lambda: S.padded(1.0, 2)):
        with pytest.raises(ValueError):
            call()


def test_methods_by_the_names_of_the_keys():
    assert "(unit two_group, m1, m3, m13 or halves" in text("leadlag", "streams")
    assert [S.app_timing(LL, u).rsplit(".", 1)[1] for u in S.TIMING_UNITS] == ["two_group", "m1", "m3", "m13",
                                                                                "halves"]
    assert [S.method(m, LL, "u") for m in ("M1", "M3", "M13")] == [
        "leadlag.m1.B_plasma.u", "leadlag.m3.B_plasma.u", "leadlag.m13.B_plasma.u"]
    assert [S.method(m, LL) for m in ("M4", "M5z", "M6", "M11", "M12")] == [
        "leadlag.m4.B_plasma", "leadlag.m5z.B_plasma", "leadlag.m6.B_plasma", "leadlag.m11.B_plasma",
        "leadlag.m12.B_plasma"]
    for name, ordering in (("M3", None), ("M6", "u"), ("M2", "u"), ("M5", None), ("M7", None), ("m3", "u")):
        with pytest.raises(ValueError):                 # M2 and M5 run in simulation only; M7 draws nothing
            S.method(name, LL, ordering)
    with pytest.raises(ValueError):
        S.app_timing(LL, "m6")


def test_tier_a_takes_the_file_name_as_the_lineage():
    assert "with <lineage> = the file name" in text("leadlag", "streams")
    assert S.m10u("T_cell") == "leadlag.m10u.T_cell" and S.m10u("Myeloid.h5ad") == "leadlag.m10u.Myeloid.h5ad"
    assert S.m3("Kidney_Immune", "u") == "leadlag.m3.Kidney_Immune.u"
    assert S.m10("B_cell", "literature.u") == "leadlag.m10.B_cell.literature.u"


@pytest.mark.parametrize("call", [
    lambda: S.m6("B plasma"), lambda: S.m6(""), lambda: S.m6("a..b"), lambda: S.m6(".a"), lambda: S.m6(None),
    lambda: S.halves(LL, "donors"), lambda: S.half_root(LL, "Donor", 1), lambda: S.controls(LL, "e2"),
    lambda: S.controls(LL, "e2.u.x"), lambda: S.decoys(LL, "e2. u"), lambda: S.m10_pool_boot(""),
    lambda: S.analysis("e2.u"), lambda: S.analysis("e2", "two group"), lambda: S.m3(LL, "u.x"),
    lambda: S.m10u("a/b"),
])
def test_refused_parts(call):
    with pytest.raises(ValueError):
        call()


def test_distinct_draws_have_distinct_labels_and_seeds():
    made = []
    for lineage in ("B_plasma", "mono_macro"):
        made += [S.gene_split(lineage), S.count_split(lineage), S.m11_pairs(lineage)]
        made += [S.halves(lineage, k) for k in S.KINDS]
        made += [S.half_root(lineage, k, h) for k in S.KINDS for h in range(3)]
        made += [S.placebo(lineage, j) for j in range(3)]
        made += [S.placebo_two_group(lineage, j) for j in range(3)]
        made += [S.placebo_two_group(lineage, j, k, h) for j in range(2) for k in S.KINDS for h in range(2)]
        made += [S.placebo_expected(lineage, k) for k in range(3)]
        made += [S.placebo_two_group_app(lineage, j) for j in (20, 21, 999)]
        made += [S.method(m, lineage, o) for m in S.ORDERING_METHODS for o in ("u", "two_group00", "two_group01")]
        made += [S.method(m, lineage) for m in S.LINEAGE_METHODS]
        made += [S.app_timing(lineage, u) for u in S.TIMING_UNITS]
        for a in ("e2.u", "e2.two_group00", "literature.u"):
            made += [S.controls(lineage, a), S.decoys(lineage, a), S.m10(lineage, a), S.m10_boot(lineage, a)]
    made += [S.m10_pool_boot("e2.u"), S.m10u("T_cell"), S.m10u("B_cell")]
    assert len(set(made)) == len(made) and all(x.startswith("leadlag.") and " " not in x for x in made)
    assert len({common.seed_for(x) for x in made}) == len(made)
    # the draw families of the two keys, each with its own second token
    families = {x.split(".")[1] for x in made}
    assert families == {"gene_split", "count_split", "m11_pairs", "halves", "half_root", "placebo",
                        "placebo_two_group", "placebo_expected", "placebo_two_group_app", "m1", "m3", "m13", "m4",
                        "m5z", "m6", "m11", "m12", "app_timing", "controls", "decoys", "m10", "m10_boot",
                        "m10_pool_boot", "m10u"}
    assert common.seed_for(S.half_root("B_plasma", "donor", 7)) == common.seed_for(
        "leadlag.half_root.B_plasma.donor.h007")
