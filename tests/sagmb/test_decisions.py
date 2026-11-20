from __future__ import annotations

import importlib
import re
import shutil

import pandas as pd
import pytest

from sagmb import common, decisions, decisions_g1, decisions_s0, decisions_s1


def test_committed_log_is_valid():
    df = decisions.read_log()
    assert len(df) > 0, "run: python -m sagmb.decisions write s0"
    assert decisions.validate(df) == []


@pytest.mark.parametrize("module", ["s0", "s1", "g1", "f1"])
def test_committed_log_matches_the_writer(module):
    """The committed rows of the snapshot modules are those of their writer (python -m sagmb.decisions write <m>)."""
    df = decisions.read_log()
    got = df[df["module"] == module].drop(columns="module").reset_index(drop=True)
    want = pd.DataFrame(importlib.import_module(f"sagmb.decisions_{module}").rows())[decisions.COLUMNS[1:]]
    pd.testing.assert_frame_equal(got, want, check_dtype=False)


def test_every_shared_key_has_a_prespecified_row():
    assert not [k for k in decisions.coverage() if k.startswith("pre.shared.")]


def test_every_prespecified_key_has_a_row():
    """Also the keys of the sections still pending F1 that a gate decided (sim, cond, leadlag, assoc at G1)."""
    assert decisions.coverage() == []


def test_superseded_pre_rows_keep_a_distinct_id_and_point_to_the_current_row():
    df = decisions.read_log()
    pre = df[df["id"].str.startswith("pre.")]
    current = pre[pre["status"] == "prespecified"].set_index("id")
    assert not [i for i in current.index if "~" in i]
    old = pre[pre["status"] == "superseded"]
    assert len(old) >= 11
    for _, r in old.iterrows():
        base, sep, tag = r["id"].partition("~")
        assert sep and re.fullmatch(r"[a-z][a-z0-9]*", tag), r["id"]
        assert base in current.index and base in r["note"], r["id"]
        assert r["date"] <= current.loc[base, "date"], r["id"]
        assert r["item"].split(" = ")[0] == base.split(".", 2)[2], r["id"]


def test_g1_rows():
    df = pd.DataFrame([{"module": "g1", **r} for r in decisions_g1.rows()])[decisions.COLUMNS]
    assert decisions.validate(df) == []
    assert set(df["date"]) == {"2026-10-27"} and set(df["status"]) == {"author_decision", "prespecified"}
    auth = df[df["status"] == "author_decision"]
    assert all(i.startswith("g1_") for i in auth["id"])
    codes = {it.split(":")[0] for it in auth["item"]}
    checklist = {"C-a", "C-b", "C-c", "F", "L"} | {f"D{i}" for i in range(1, 16)}
    assert checklist <= codes
    assert "g1_dominant_gene_regex" in set(auth["id"])
    pre = df[df["status"] == "prespecified"]
    assert set(pre["id"]) == {f"pre.{s}.{k}" for s, items in decisions_g1.PRE.items() for k in items}


# memo rule 5.3: choices made after the full-data design look say so; some carry what they were made after
AFTER_LOOK = {"D1": (), "D2": (), "D3": (), "D4": (), "D5": ("1% jitter", "0.75"), "D6": (),
              "D7": (), "D8": ("7 of 12", "AT2_AT1"), "D9": ("placebo-u correlations",), "D10": ("N2 exposure",),
              "D12": ("per-state donor counts",)}


def test_g1_rows_say_when_a_choice_followed_the_full_data_look():
    for r in decisions_g1.rows():
        code = r["item"].split(":")[0]
        if r["status"] == "author_decision" and code in AFTER_LOOK:
            assert decisions_g1.AFTER in r["note"], r["id"]
            assert all(w in r["note"] for w in AFTER_LOOK[code]), r["id"]
        cited = set(re.findall(r"\bD\d+\b", r["note"])) if r["status"] == "prespecified" else set()
        if cited & set(AFTER_LOOK):
            assert decisions_g1.AFTER in r["note"], r["id"]


def test_g1_names_only_existing_prespecified_keys():
    sections = "|".join(s for s in common.PRESPECIFIED if s != "pending_f1")
    for r in decisions_g1.rows():
        text = r["note"] + (" " + r["item"] if r["status"] == "author_decision" else "")
        for sec, key in re.findall(rf"\b({sections})\.([a-z][a-z0-9_]*)", text):
            assert key in common.PRESPECIFIED[sec], (r["id"], f"{sec}.{key}")


def test_g1_notes_name_the_s1_stages_that_read_their_key():
    """The reader clause of each G1 key's note names exactly the S1 stages that hash the key (which outputs go
    stale when it changes), and 'the marginals tables' exactly when the marginals 'tables' step reads it."""
    from sagmb.data import extract, marginals
    from sagmb.leadlag import pseudotime
    stages = {"extract": {"shared": extract.SHARED_KEYS, "leadlag": extract.LEADLAG_KEYS},
              "marginals": marginals.DATASET_KEYS,
              "pseudotime": {"shared": pseudotime.SHARED_KEYS, "leadlag": pseudotime.PSEUDOTIME_KEYS}}
    clause = re.compile(r"read by (?:no S1 stage|the ([a-z, ]+?) stages?)( and by the marginals tables)?(?=[;( ]|$)")
    for r in decisions_g1.rows():
        if r["status"] != "prespecified":
            continue
        sec, key = r["id"].split(".", 2)[1:]
        found = clause.findall(r["note"])
        assert len(found) == 1, r["id"]
        named, tables = found[0]
        want = {s for s, keys in stages.items() if key in keys.get(sec, ())}
        assert set(re.split(r", | and ", named)) - {""} == want, r["id"]
        assert bool(tables) == (key in marginals.TABLES_KEYS.get(sec, ())), r["id"]


def test_g1_library_keys_name_every_stage_that_hashes_them():
    for key in ("library_genes", "log_transform", "size_factor_excluded_genes"):
        assert "read by the extract, marginals and pseudotime stages" in decisions_g1.NOTES[f"shared.{key}"], key


# deviations from the plan, an annex or a critique that a G1 row confirms are labelled as such
DEVIATIONS = {"g1_d3_state_map": "deviation from the leaf rule of plan v1 section 2",
              "pre.shared.state_definition": "deviation from plan v1 section 2",
              "g1_d5_dpt_root": "deviation from design-leadlag section 4",
              "pre.leadlag.dpt": "deviation from design-leadlag section 4",
              "pre.leadlag.confirmatory": "deviation from design-leadlag Tier B",
              "g1_d12_j_min": "deviation from critique m-16",
              "pre.cond.j_min_rule": "confirmed by the author as a deviation from critique m-16"}


def test_g1_rows_label_the_deviations_they_confirm():
    rows = {r["id"]: r for r in decisions_g1.rows()}
    for i, phrase in DEVIATIONS.items():
        assert phrase in rows[i]["item"] + " " + rows[i]["note"], i


def test_g1_code_fix_row_names_every_fix_and_both_parts_of_c2():
    """Item F lists C1-C17 (ranges such as C2-C5 count every fix in them); C2 is the correction of the 4 S1
    timing rows and pipeline_environment.json (head 506d6d4, not ac2a121) and the per-stage git head."""
    item = {r["id"]: r for r in decisions_g1.rows()}["g1_f_code_fixes"]["item"]
    fixes = set()
    for a, b in re.findall(r"\bC(\d+)(?:-C(\d+))?\b", item):
        fixes |= set(range(int(a), int(b or a) + 1))
    assert fixes == set(range(1, 18))
    c2 = item.split("C2: ", 1)[1].split("; C3:", 1)[0]
    assert "4 S1 timing rows and pipeline_environment.json" in c2 and "506d6d4 instead of ac2a121" in c2
    assert "git head recorded per stage" in c2


def test_g1_supersedes_the_rows_it_replaces():
    """A key decided at G1 that had an earlier row keeps that row, superseded, in its own module."""
    older = {r["id"]: r for m in (decisions_s0, decisions_s1) for r in m.rows()}
    snapshots = {"shared": [decisions_s0.SHARED, decisions_s1.SHARED, decisions_s1.REVISED["shared"]],
                 "leadlag": [decisions_s1.LEADLAG, decisions_s1.REVISED["leadlag"]]}
    n_replaced = 0
    for r in decisions_g1.rows():
        if not r["id"].startswith("pre."):
            continue
        sec, key = r["id"].split(".", 2)[1:]
        assert r["id"] not in older, r["id"]
        had = any(key in snap for snap in snapshots.get(sec, []))
        kept = [i for i in older if i.startswith(r["id"] + "~")]
        assert bool(kept) == had, r["id"]
        assert all(older[i]["status"] == "superseded" for i in kept), r["id"]
        n_replaced += had
    assert n_replaced == 8


def test_prespecified_rows_match_the_current_values():
    """A PRESPECIFIED value changed without a new dated row fails here (rows are literal snapshots)."""
    df = decisions.read_log()
    df = df[df["status"] == "prespecified"]
    for sec in [s for s in common.PRESPECIFIED if s != "pending_f1"]:
        for k, v in common.PRESPECIFIED[sec].items():
            r = df[df["id"] == f"pre.{sec}.{k}"]
            assert len(r) == 1, f"pre.{sec}.{k}"
            assert r["item"].iloc[0] == f"{k} = {common.canonical_json(v)}", f"pre.{sec}.{k} changed"


# Patterns that must never reach the public log; the names and ids themselves live only in the private log.
# The second line holds private paths (home, external drive, temporary scratch directories).
PRIVATE_PATTERNS = [r"SAGMB\.\d{4}\.\d{4}", r"PONE-D-\d{2}-\d{5}", r"archive_private", r"tracking\.csv",
                    r"\brejected\b",
                    r"/Users/", r"/Volumes/", r"/private/", r"scratchpad", r"\bSCR/"]


def test_public_log_matches_no_private_pattern():
    text = common.DECISION_LOG.read_text()
    assert not [p for p in PRIVATE_PATTERNS if re.search(p, text)]


@pytest.mark.parametrize("module", ["s0", "s1", "g1", "f1"])
def test_writer_rows_match_no_private_pattern(module):
    rows = importlib.import_module(f"sagmb.decisions_{module}").rows()
    text = "\n".join(f"{r['id']} {r['item']} {r['note']}" for r in rows)
    assert not [p for p in PRIVATE_PATTERNS if re.search(p, text)]


def repeats(name: str, public: str) -> bool:
    """Whether ``public`` repeats a private name: the full name anywhere, its last name anywhere when it has more than
    three letters, and a last name of three letters or fewer only as a whole word (case-sensitive, not next to a
    letter), which an ordinary word that starts with it is not ('Qatar' for a last name 'Qa')."""
    last = name.split()[-1]
    if name in public or (len(last) > 3 and last in public):
        return True
    return len(last) <= 3 and re.search(rf"(?<![^\W\d_]){re.escape(last)}(?![^\W\d_])", public) is not None


def test_a_short_last_name_repeats_only_as_a_word():
    """The rule of the private-name test on synthetic names: a last name of three letters or fewer counts as a whole
    word only, a longer one and the full name anywhere."""
    assert repeats("Jane Qa", "see Qa et al. (2020)") and repeats("Jane Qa", "(Qa)") and repeats("Jane Qa", "Qa1")
    assert not repeats("Jane Qa", "Qatar") and not repeats("Jane Qa", "IQa") and not repeats("Jane Qa", "qa")
    assert repeats("Jane Qa", "Jane Qa wrote") and repeats("Ana Zorvex", "Zorvexian")
    assert not repeats("Ana Zorvex", "zorvex")


@pytest.mark.data
def test_public_log_repeats_nothing_from_the_private_log():
    """Names of people (e.g. suggested referees) and manuscript ids of the private log stay out of the public one."""
    if not common.PRIVATE_DECISION_LOG.exists():
        pytest.skip("private decision log not present (fresh clone)")
    public = common.DECISION_LOG.read_text()
    priv = decisions.read_log(common.PRIVATE_DECISION_LOG)
    names = []
    for item in priv.loc[priv["id"] == "g0_referees", "item"]:
        body = item.split(":", 1)[1]
        names += [n.strip().removeprefix("alternate").strip() for n in re.split(r"[;,]", body) if n.strip()]
    assert names, "no referee names parsed from the private log"
    for n in names:
        assert not repeats(n, public), n
    for item in priv["item"]:
        for mid in re.findall(r"SAGMB\.\d{4}\.\d{4}|PONE-D-\d{2}-\d{5}", item):
            assert mid not in public, mid


def test_private_rows_go_to_the_private_log(tmp_log, monkeypatch):
    log, _ = tmp_log
    priv = log.parent / "private" / "private_decisions.csv"
    priv.parent.mkdir()
    private = [dict(id="p1", date="2026-10-26", status="author_decision", item="Jane Doe", note="")]
    monkeypatch.setattr(decisions_s0, "private_rows", lambda: private, raising=False)
    decisions.write_rows("s0", path=log, private_path=priv)
    assert list(decisions.read_log(priv)["id"]) == ["p1"]
    assert "Jane Doe" not in log.read_text()
    shutil.rmtree(priv.parent)
    decisions.write_rows("s0", path=log, private_path=priv)            # no private directory: skipped
    assert not priv.exists()


def test_frozen_prespecified_rows_cannot_change(tmp_log, monkeypatch):
    log, ff = tmp_log
    row = dict(id="pre.shared.seed", date="2026-10-26", status="prespecified", item="seed = 1", note="")
    decisions.write_module_rows("m", [row])
    ff.write_text('{"F1": {"hash": "x", "date": "2026-10-27", "sections": ["shared"]}}')
    decisions.write_module_rows("m", [row])                               # unchanged: fine
    with pytest.raises(ValueError):
        decisions.write_module_rows("m", [dict(row, item="seed = 2")])     # silent edit
    with pytest.raises(ValueError):
        decisions.write_module_rows("m", [dict(row, date="2026-10-27")])   # backdating / redating
    with pytest.raises(ValueError):
        decisions.write_module_rows("m", [])                              # removal
    decisions.write_module_rows("m", [dict(row, status="superseded"),
                                      dict(id="ph", date="2026-10-28", status="post_hoc", item="x", note="")])


def test_rewriting_a_module_keeps_its_position(tmp_log):
    log, _ = tmp_log
    r = lambda i: dict(id=i, date="2026-10-26", status="module_design", item=i, note="")
    decisions.write_module_rows("a", [r("a1")])
    decisions.write_module_rows("b", [r("b1")])
    decisions.write_module_rows("a", [r("a1"), r("a2")])
    assert list(decisions.read_log(log)["id"]) == ["a1", "a2", "b1"]


def test_written_freezes_are_covered():
    for level, entry in common.read_freeze().items():
        assert decisions.coverage(level, on_or_before=entry["date"]) == []


def test_write_module_rows_is_idempotent(tmp_log):
    log, _ = tmp_log
    rows = [dict(id="a1", date="2026-10-26", status="module_design", item="x", note="")]
    decisions.write_module_rows("m", rows)
    decisions.write_module_rows("m", rows)
    decisions.write_module_rows("n", [dict(id="b1", date="2026-10-26", status="sensitivity", item="y", note="")])
    df = decisions.read_log(log)
    assert list(df["id"]) == ["a1", "b1"]
    assert decisions.has_row("a1") and decisions.has_row("b1", status="sensitivity")
    assert not decisions.has_row("b1", status="post_hoc")


@pytest.mark.parametrize("bad", [
    dict(id="x", date="2026-10-26", status="whatever", item="i", note=""),
    dict(id="x", date="26.10.2026", status="post_hoc", item="i", note=""),
    dict(id="x", date="2026-10-26", status="post_hoc", item="  ", note=""),
    dict(id="pre.shared.seed", date="2026-10-26", status="post_hoc", item="i", note=""),
])
def test_invalid_rows_are_rejected(tmp_log, bad):
    with pytest.raises(ValueError):
        decisions.write_module_rows("m", [bad])


def test_ids_are_unique_across_modules(tmp_log):
    decisions.write_module_rows("m", [dict(id="dup", date="2026-10-26", status="post_hoc", item="i", note="")])
    with pytest.raises(ValueError):
        decisions.write_module_rows("n", [dict(id="dup", date="2026-10-26", status="post_hoc", item="i", note="")])
