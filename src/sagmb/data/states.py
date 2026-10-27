"""Cell states of the SAGMB analysis: the state map, regime eligibility and the fate of every source label.

A *state* (regime) is a ``cell_type`` label after PRESPECIFIED ``shared.state_map`` and ``shared.excluded_states``
(``shared.state_definition``, reviewed at gate G1: only the naive and activated CD4-positive and CD8-positive
alpha-beta T cell labels are merged into their parents; every other kept label, including tissue-resident
macrophage, colon macrophage and microglial cell, is its own state; generic labels are dropped by definition):

* a label in ``excluded_states`` (anucleate: erythrocyte, platelet) has no state (``excluded_anucleate``);
* a label in ``state_map.generic_dropped`` has no state (``dropped_generic``);
* a label in ``state_map.merge`` takes the state of its parent label (``merged``);
* every other label is its own state (``kept``).

A state is *regime-eligible* in a dataset when enough donors have an eligible 10x 3' v3 block of it
(``shared.regime_eligibility``: immune "at least 8 donors", lung "all 4 donors"; a block is eligible when it has
>= ``block_min_cells`` QC cells).  Kidney has no regime rule (its role is the run-split placebo), so none of its
states is regime-eligible.  ``label_fates`` gives every source label one fate: ``kept``, ``merged``,
``dropped_generic``, ``excluded_anucleate``, ``excluded_dedup`` (immune-compartment cells of lung and kidney,
which belong to the immune file) or ``ineligible`` (a kept or merged label whose state is not regime-eligible).
Only labels and design counts enter; no expression value is read.

``lexical_parents`` flags kept labels nested by name in another kept label (the words of the parent occur, in
order, among the child's words: "tissue-resident macrophage" in "macrophage").  It is a proxy for the Cell Ontology
is_a parent, which the extract does not carry; it misses the nestings that the names do not show, and it was shown
at G1 for the author's review of the state map (which kept the nested labels as their own states).

    PYTHONPATH=src python -m sagmb.data.states map          # the state map and exclusions as a table
    PYTHONPATH=src python -m sagmb.data.states rules        # the parsed regime-eligibility rules
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import common

MAPPINGS = ("kept", "merged", "dropped_generic", "excluded_anucleate")
FATES = ("kept", "merged", "dropped_generic", "excluded_anucleate", "excluded_dedup", "ineligible")
ELIGIBILITY_STRATUM = "3p"
# datasets used only for tests and smoke runs take the rule of the dataset they are a subset of
RULE_ALIASES = {"immune_subset_20000": "immune"}


def _shared() -> dict:
    return common.PRESPECIFIED["shared"]


# ----------------------------------------------------------------------------
# State map
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class StateCall:
    label: str
    state: str | None
    mapping: str          # one of MAPPINGS
    reason: str


def map_label(label: str) -> StateCall:
    """The state of one ``cell_type`` label (None when the label is excluded or dropped), with the reason."""
    lab = str(label)
    sm = _shared()["state_map"]
    excluded = set(_shared()["excluded_states"])
    if lab in excluded:
        return StateCall(lab, None, "excluded_anucleate", "anucleate state (shared.excluded_states)")
    if lab in set(sm["generic_dropped"]):
        return StateCall(lab, None, "dropped_generic", "generic label without subtype (state_map.generic_dropped)")
    if lab in sm["merge"]:
        parent = sm["merge"][lab]
        if parent in excluded or parent in set(sm["generic_dropped"]) or parent in sm["merge"]:
            raise ValueError(f"state_map merges {lab!r} into {parent!r}, which is not a kept label")
        return StateCall(lab, parent, "merged", f"merged into {parent} (state_map.merge)")
    return StateCall(lab, lab, "kept", "own state")


def state_of(label: str) -> str | None:
    return map_label(label).state


def map_states(labels) -> pd.DataFrame:
    """One row per distinct label: ``label``, ``state`` (None if excluded/dropped), ``mapping``, ``reason``."""
    labs = sorted({str(x) for x in labels})
    calls = [map_label(x) for x in labs]
    return pd.DataFrame({"label": [c.label for c in calls], "state": [c.state for c in calls],
                         "mapping": [c.mapping for c in calls], "reason": [c.reason for c in calls]})


def cell_states(cell_type: pd.Series) -> pd.Series:
    """The state of every cell (object dtype, None where the label has no state), mapped once per label."""
    ct = cell_type.astype(str)
    lut = {lab: state_of(lab) for lab in pd.unique(ct)}
    return pd.Series([lut[v] for v in ct], index=cell_type.index, dtype=object, name="state")


_WORD = re.compile(r"[a-z0-9][a-z0-9+-]*")


def label_words(label: str) -> tuple[str, ...]:
    """Lower-case words of a label; punctuation other than '-' and '+' separates words."""
    return tuple(_WORD.findall(str(label).lower()))


def _in_order(short: tuple, long: tuple) -> bool:
    it = iter(long)
    return all(w in it for w in short)          # each ``in`` consumes the iterator: an ordered subsequence


def lexical_parents(labels) -> dict:
    """{label: [labels whose words occur, in order, among its words]} over ``labels`` (labels without such a
    parent are not keys).  A proxy for the Cell Ontology parent; see the module docstring."""
    labs = sorted({str(x) for x in labels})
    words = {lab: label_words(lab) for lab in labs}
    out = {}
    for a in labs:
        ps = [b for b in labs if b != a and 0 < len(words[b]) < len(words[a]) and _in_order(words[b], words[a])]
        if ps:
            out[a] = ps
    return out


def lineage_of_state(dataset: str) -> dict:
    """{state: lineage name} for the PRESPECIFIED leadlag lineages of ``dataset`` (aliases resolved)."""
    ds = RULE_ALIASES.get(dataset, dataset)
    out = {}
    for name, lin in common.PRESPECIFIED["leadlag"]["lineages"].items():
        if lin["dataset"] == ds:
            for s in lin["states"]:
                out[s] = name
    return out


# ----------------------------------------------------------------------------
# Regime eligibility
# ----------------------------------------------------------------------------
_RULE_AT_LEAST = re.compile(r"^at least (\d+) donors with an eligible block of the state$")
_RULE_ALL = re.compile(r"^all (\d+) donors with an eligible block of the state$")


def regime_rule(dataset: str) -> dict | None:
    """The parsed PRESPECIFIED regime-eligibility rule of ``dataset``: {kind, min_donors, text}, or None.

    ``kind`` is ``at_least`` or ``all``; an unrecognised wording raises, so a change of the text cannot pass
    silently.
    """
    rules = _shared()["regime_eligibility"]
    key = RULE_ALIASES.get(dataset, dataset)
    if key not in rules:
        return None
    text = str(rules[key]).strip()
    for kind, pat in (("at_least", _RULE_AT_LEAST), ("all", _RULE_ALL)):
        m = pat.match(text)
        if m:
            return {"kind": kind, "min_donors": int(m.group(1)), "text": text, "rule_of": key}
    raise ValueError(f"regime_eligibility[{key!r}] = {text!r} is not a recognised rule")


def regime_eligibility(blocks: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Regime eligibility of every state of ``blocks``.

    ``blocks`` has one row per block with ``donor_id``, ``state`` (None for no state), ``stratum`` and
    ``eligible`` (block-level: >= block_min_cells QC cells).  Returns one row per state: ``state``,
    ``n_donors`` (donors with any 3p block of the state), ``n_donors_with_eligible_block`` (3p),
    ``n_eligible_blocks`` (3p), ``min_donors``, ``eligible``, ``reason``.
    """
    rule = regime_rule(dataset)
    b = blocks[blocks["state"].notna()].copy()
    b3 = b[b["stratum"] == ELIGIBILITY_STRATUM]
    states = sorted(b["state"].astype(str).unique())
    n_dataset_donors = int(blocks.loc[blocks["stratum"] == ELIGIBILITY_STRATUM, "donor_id"].nunique())
    rows = []
    for s in states:
        bs = b3[b3["state"] == s]
        el = bs[bs["eligible"].astype(bool)]
        nd = int(el["donor_id"].nunique())
        row = {"state": s, "n_donors": int(bs["donor_id"].nunique()), "n_donors_with_eligible_block": nd,
               "n_eligible_blocks": int(len(el))}
        if rule is None:
            row.update(min_donors=np.nan, eligible=False,
                       reason=f"no regime_eligibility rule for {dataset} "
                              f"(role {_shared()['datasets'].get(dataset, 'unknown')})")
        else:
            need = rule["min_donors"]
            ok = nd >= need
            note = ""
            if rule["kind"] == "all" and n_dataset_donors != need:
                note = f"; the dataset has {n_dataset_donors} donors with 3p blocks, the rule names {need}"
            row.update(min_donors=need, eligible=bool(ok),
                       reason=(f"{nd} donors with an eligible 3p block ({'>=' if ok else '<'} {need}){note}"))
        rows.append(row)
    cols = ["state", "n_donors", "n_donors_with_eligible_block", "n_eligible_blocks", "min_donors", "eligible",
            "reason"]
    return pd.DataFrame(rows, columns=cols)


def eligible_states(blocks: pd.DataFrame, dataset: str) -> list[str]:
    el = regime_eligibility(blocks, dataset)
    return sorted(el.loc[el["eligible"], "state"].tolist())


# ----------------------------------------------------------------------------
# Fate of every source label
# ----------------------------------------------------------------------------


def label_fates(labels: pd.DataFrame, eligibility: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """The fate of every source label of ``dataset``.

    ``labels`` has one row per source label with ``label`` and ``n_cells`` (optionally ``excluded_dedup``,
    True for labels whose cells were removed by the dedup rule); ``eligibility`` is ``regime_eligibility``.
    Returns ``dataset, label, state, fate, n_cells, n_donors_with_eligible_block, eligible, reason``.
    """
    el = eligibility.set_index("state") if len(eligibility) else pd.DataFrame(
        columns=["n_donors_with_eligible_block", "eligible", "reason"])
    has_rule = regime_rule(dataset) is not None
    rows = []
    for r in labels.itertuples(index=False):
        lab = str(r.label)
        call = map_label(lab)
        dedup = bool(getattr(r, "excluded_dedup", False))
        nd, elig = 0, False
        if call.state is not None and call.state in el.index:
            nd = int(el.loc[call.state, "n_donors_with_eligible_block"])
            elig = bool(el.loc[call.state, "eligible"])
        if dedup:
            fate, reason = "excluded_dedup", "immune-compartment cells of this file belong to the immune dataset"
            nd, elig = 0, False
        elif call.state is None:
            fate, reason = call.mapping, call.reason
        elif elig or not has_rule:
            fate = call.mapping
            reason = call.reason
            if not has_rule:
                st = el.loc[call.state, "reason"] if call.state in el.index else f"no regime rule for {dataset}"
                reason = f"{call.reason}; {st}"
        else:
            fate = "ineligible"
            st = el.loc[call.state, "reason"] if call.state in el.index else "no eligible 3p block of the state"
            reason = (f"{call.reason}; " if call.mapping == "merged" else "") + st
        rows.append({"dataset": dataset, "label": lab, "state": call.state if not dedup else None, "fate": fate,
                     "n_cells": int(r.n_cells), "n_donors_with_eligible_block": nd, "eligible": elig,
                     "reason": reason})
    cols = ["dataset", "label", "state", "fate", "n_cells", "n_donors_with_eligible_block", "eligible", "reason"]
    return pd.DataFrame(rows, columns=cols).sort_values(["dataset", "label"]).reset_index(drop=True)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------


def _map_table() -> pd.DataFrame:
    sm = _shared()["state_map"]
    labels = list(sm["merge"]) + list(sm["generic_dropped"]) + list(_shared()["excluded_states"])
    return map_states(labels)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sagmb.data.states", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("map", help="the labels the state map changes, with their state and reason")
    sub.add_parser("rules", help="the parsed regime-eligibility rule of each dataset")
    a = ap.parse_args(argv)
    if a.cmd == "map":
        print(_map_table().to_string(index=False))
    else:
        for ds in common.PRESPECIFIED["shared"]["datasets"]:
            print(ds, regime_rule(ds))
    return 0


if __name__ == "__main__":
    sys.exit(main())
