from __future__ import annotations

import copy

import pandas as pd
import pytest

from sagmb import common
from sagmb.data import states as st

CD4 = "CD4-positive, alpha-beta T cell"
NAIVE_CD4 = "naive thymus-derived CD4-positive, alpha-beta T cell"


@pytest.fixture
def shared(monkeypatch):
    """A private copy of PRESPECIFIED['shared'] that a test may change."""
    sh = copy.deepcopy(common.PRESPECIFIED["shared"])
    monkeypatch.setitem(common.PRESPECIFIED, "shared", sh)
    return sh


def test_map_label_each_mapping():
    assert st.map_label("erythrocyte") == st.StateCall("erythrocyte", None, "excluded_anucleate",
                                                       "anucleate state (shared.excluded_states)")
    assert st.map_label("platelet").mapping == "excluded_anucleate"
    c = st.map_label("T cell")
    assert c.state is None and c.mapping == "dropped_generic"
    c = st.map_label(NAIVE_CD4)
    assert c.state == CD4 and c.mapping == "merged" and CD4 in c.reason
    c = st.map_label("B cell")
    assert c.state == "B cell" and c.mapping == "kept"
    assert st.state_of("monocyte") is None and st.state_of("plasma cell") == "plasma cell"


def test_prespecified_map_is_consistent():
    sm = common.PRESPECIFIED["shared"]["state_map"]
    for child, parent in sm["merge"].items():
        assert st.map_label(parent).mapping == "kept", parent
        assert child not in sm["generic_dropped"]
    assert not set(sm["generic_dropped"]) & set(common.PRESPECIFIED["shared"]["excluded_states"])
    assert set(st.MAPPINGS) <= set(st.FATES) | {"merged"}


def test_merge_into_dropped_label_raises(shared):
    shared["state_map"] = {"merge": {"x subtype": "T cell"}, "generic_dropped": ["T cell"]}
    with pytest.raises(ValueError):
        st.map_label("x subtype")


def test_cell_states_keeps_index_and_none():
    s = pd.Series(["B cell", "T cell", NAIVE_CD4, "erythrocyte"], index=[10, 11, 12, 13])
    out = st.cell_states(s)
    assert list(out.index) == [10, 11, 12, 13]
    assert out.tolist() == ["B cell", None, CD4, None]
    m = st.map_states(["B cell", "B cell", "T cell"])
    assert m["label"].tolist() == ["B cell", "T cell"] and m["mapping"].tolist() == ["kept", "dropped_generic"]


def test_regime_rules_parse():
    r = st.regime_rule("immune")
    assert r["kind"] == "at_least" and r["min_donors"] == 8
    r = st.regime_rule("lung")
    assert r["kind"] == "all" and r["min_donors"] == 4
    assert st.regime_rule("kidney") is None
    assert st.regime_rule("immune_subset_20000")["rule_of"] == "immune"


def test_unrecognised_rule_raises(shared):
    shared["regime_eligibility"] = {"immune": "most donors"}
    with pytest.raises(ValueError):
        st.regime_rule("immune")


def _blocks(spec):
    """spec: list of (state, n_donors_eligible, n_donors_ineligible, stratum)."""
    rows = []
    for state, ne, ni, stratum in spec:
        for j in range(ne):
            rows.append({"donor_id": f"D{j}", "state": state, "stratum": stratum, "eligible": True})
        for j in range(ni):
            rows.append({"donor_id": f"D{ne + j}", "state": state, "stratum": stratum, "eligible": False})
    return pd.DataFrame(rows)


def test_regime_eligibility_counts_eligible_3p_donors_only():
    b = _blocks([("A", 8, 2, "3p"), ("B", 7, 5, "3p"), ("B", 9, 0, "5p"), ("C", 0, 9, "3p"), (None, 9, 0, "3p")])
    b = pd.concat([b, pd.DataFrame([{"donor_id": "D0", "state": "A", "stratum": "3p", "eligible": True}])])
    el = st.regime_eligibility(b, "immune").set_index("state")
    assert el.loc["A", "eligible"] and el.loc["A", "n_donors_with_eligible_block"] == 8
    assert el.loc["A", "n_eligible_blocks"] == 9                 # D0 has two eligible blocks
    assert not el.loc["B", "eligible"] and el.loc["B", "n_donors_with_eligible_block"] == 7   # 5p blocks do not count
    assert not el.loc["C", "eligible"] and el.loc["C", "n_donors"] == 9
    assert "< 8" in el.loc["B", "reason"]
    assert set(el.index) == {"A", "B", "C"}
    assert st.eligible_states(b, "immune") == ["A"]


def test_regime_eligibility_lung_all_donors_and_kidney_none():
    b = _blocks([("AT2", 4, 0, "3p"), ("AT1", 3, 1, "3p")])
    el = st.regime_eligibility(b, "lung").set_index("state")
    assert el.loc["AT2", "eligible"] and not el.loc["AT1", "eligible"]
    k = st.regime_eligibility(_blocks([("kidney epithelial cell", 1, 0, "3p")]), "kidney")
    assert not k["eligible"].any() and "no regime_eligibility rule" in k["reason"].iloc[0]


def test_label_fates_every_fate():
    b = _blocks([("B cell", 9, 0, "3p"), (CD4, 3, 0, "3p"), ("plasma cell", 2, 0, "3p")])
    el = st.regime_eligibility(b, "immune")
    labels = pd.DataFrame({"label": ["B cell", NAIVE_CD4, CD4, "T cell", "erythrocyte", "plasma cell", "rare cell",
                                     "lung macrophage"],
                           "n_cells": [900, 50, 400, 70, 10, 30, 5, 3],
                           "excluded_dedup": [False] * 7 + [True]})
    f = st.label_fates(labels, el, "immune").set_index("label")
    assert f.loc["B cell", "fate"] == "kept" and f.loc["B cell", "eligible"]
    assert f.loc[NAIVE_CD4, "fate"] == "ineligible" and "merged into" in f.loc[NAIVE_CD4, "reason"]
    assert f.loc[NAIVE_CD4, "state"] == CD4 and f.loc[CD4, "fate"] == "ineligible"
    assert f.loc["T cell", "fate"] == "dropped_generic" and f.loc["T cell", "state"] is None
    assert f.loc["erythrocyte", "fate"] == "excluded_anucleate"
    assert f.loc["plasma cell", "n_donors_with_eligible_block"] == 2
    assert f.loc["rare cell", "fate"] == "ineligible" and "no eligible 3p block" in f.loc["rare cell", "reason"]
    assert f.loc["lung macrophage", "fate"] == "excluded_dedup"
    assert set(f["fate"]) <= set(st.FATES)
    assert f["n_cells"].sum() == labels["n_cells"].sum()


def test_label_fates_merged_into_eligible_state():
    b = _blocks([(CD4, 9, 0, "3p")])
    f = st.label_fates(pd.DataFrame({"label": [NAIVE_CD4], "n_cells": [5]}), st.regime_eligibility(b, "immune"),
                       "immune")
    assert f["fate"].iloc[0] == "merged" and bool(f["eligible"].iloc[0])


def test_kidney_labels_are_kept_but_not_eligible():
    b = _blocks([("kidney epithelial cell", 1, 0, "3p")])
    f = st.label_fates(pd.DataFrame({"label": ["kidney epithelial cell"], "n_cells": [9000]}),
                       st.regime_eligibility(b, "kidney"), "kidney")
    assert f["fate"].iloc[0] == "kept" and not f["eligible"].iloc[0]
    assert "no regime_eligibility rule" in f["reason"].iloc[0]


def test_lineage_states():
    lin = st.lineage_of_state("immune")
    assert lin["B cell"] == "B_plasma" and lin["macrophage"] == "mono_macro"
    assert st.lineage_of_state("immune_subset_20000") == lin
    assert "pulmonary alveolar type 1 cell" in st.lineage_of_state("lung")
    assert st.lineage_of_state("kidney") == {}
    for name, l in common.PRESPECIFIED["leadlag"]["lineages"].items():
        for s in l["states"]:
            assert st.map_label(s).mapping == "kept", (name, s)


def test_cli(capsys):
    assert st.main(["map"]) == 0
    out = capsys.readouterr().out
    assert NAIVE_CD4 in out and "dropped_generic" in out
    assert st.main(["rules"]) == 0
    assert "at_least" in capsys.readouterr().out


def test_label_words():
    assert st.label_words(CD4) == ("cd4-positive", "alpha-beta", "t", "cell")
    assert st.label_words("CD16-positive, CD56-dim natural killer cell, human")[-3:] == ("killer", "cell", "human")


def test_lexical_parents():
    labels = ["macrophage", "tissue-resident macrophage", "alveolar macrophage", "B cell", "naive B cell", CD4,
              "CD4-positive, alpha-beta memory T cell", "CD8-positive, alpha-beta T cell", "plasma cell",
              "natural killer cell", "CD16-positive, CD56-dim natural killer cell, human",
              "pulmonary alveolar type 1 cell", "pulmonary alveolar type 2 cell", "regulatory T cell"]
    p = st.lexical_parents(labels)
    assert p["tissue-resident macrophage"] == ["macrophage"] and p["alveolar macrophage"] == ["macrophage"]
    assert p["naive B cell"] == ["B cell"]
    assert p["CD4-positive, alpha-beta memory T cell"] == [CD4]              # words in order, not contiguous
    assert p["CD16-positive, CD56-dim natural killer cell, human"] == ["natural killer cell"]
    for lab in ("macrophage", "B cell", CD4, "CD8-positive, alpha-beta T cell", "plasma cell",
                "pulmonary alveolar type 1 cell", "pulmonary alveolar type 2 cell"):
        assert lab not in p, lab
    assert "regulatory T cell" not in p                                      # names only: no CD4 word in it
    assert st.lexical_parents(["B cell", "B cell"]) == {}


def test_g1_state_map_default():
    """Gate G1, default (a): only the naive/activated CD4 and CD8 alpha-beta T merges; the nested macrophage labels
    stay their own states and the populous generic labels are dropped by definition."""
    sm = common.PRESPECIFIED["shared"]["state_map"]
    assert set(sm["merge"].values()) == {CD4, "CD8-positive, alpha-beta T cell"}
    assert all(k.startswith(("naive thymus-derived ", "activated ")) for k in sm["merge"])
    for lab in ("tissue-resident macrophage", "colon macrophage", "microglial cell", "regulatory T cell"):
        assert st.map_label(lab).mapping == "kept" and st.state_of(lab) == lab
        if lab != "regulatory T cell":
            assert lab in common.PRESPECIFIED["shared"]["state_definition"]
    for lab in ("monocyte", "mononuclear phagocyte"):
        assert st.map_label(lab).mapping == "dropped_generic"
    assert "dropped even when populous" in common.PRESPECIFIED["shared"]["state_definition"]
