"""Tests of the reference-input and source-file registry (``sagmb.data.inputs``).

Fixture tests run on tiny files in a temporary directory (no network: downloads are stubbed); ``data`` tests
check the real copies and h5ad files against the committed manifest and skip when a file is absent.
"""
from __future__ import annotations

import copy
import hashlib
import json
import pickle
import re
import shutil

import numpy as np
import pandas as pd
import pytest

from sagmb import common, decisions, decisions_inputs, decisions_s0
from sagmb.data import inputs

IMMUNE_ID = "e62b0182-368f-4875-8ac1-f49e3d5eda60"
CITATION = ("Publication: https://doi.org/10.1126/science.abl4896 Dataset Version: "
            "https://datasets.cellxgene.cziscience.com/{uuid}.h5ad curated and distributed by CZ CELLxGENE "
            "Discover in Collection: https://cellxgene.cziscience.com/collections/{coll}")

# ----------------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------------


def _collectri_df() -> pd.DataFrame:
    n = 4
    return pd.DataFrame({
        "source": ["P1", "P2", "COMPLEX:P3_P4", "P1"], "target": ["Q1", "Q2", "Q1", "Q9"],
        "source_genesymbol": ["TF1", "TF2", "TF3_TF4", "TF1"], "target_genesymbol": ["G1", "G2", "G1", "G1"],
        "is_directed": [True] * n, "is_stimulation": [True, False, True, True],
        "is_inhibition": [False, True, False, False], "consensus_direction": [True] * n,
        "consensus_stimulation": [True, False, True, True], "consensus_inhibition": [False, True, False, False],
        "sources": ["CollecTRI"] * n, "references": [None, "CollecTRI:1", "CollecTRI:2", "CollecTRI:3"],
        "curation_effort": [1, 2, 3, 4], "extra_attrs": ["{}"] * n, "evidences": ["{}"] * n})


def _dorothea_df() -> pd.DataFrame:
    return pd.DataFrame({
        "source": ["P1", "P2", "P3", "P4", "P5"], "target": ["Q1", "Q2", "Q3", "Q4", "Q5"],
        "source_genesymbol": ["TF1", "TF2", "TF3", "TF4", "TF5"],
        "target_genesymbol": ["G1", "G2", "G3", "G4", "G5"],
        "is_stimulation": [1, 0, 1, 1, 0], "dorothea_level": ["A", "B;D", "C", "D", "A;D"],
        "dorothea_coexp": [False, True, False, True, False], "dorothea_curated": [True] * 5,
        "dorothea_chipseq": [False] * 5, "dorothea_tfbs": [False] * 5})


TRRUST_TXT = "TF1\tG1\tActivation\t123\nTF2\tG2\tRepression\t456;789\nTF1\tG1\tUnknown\t111\n"
LAMBERT_TXT = (",Ensembl ID,HGNC symbol,DBD,Is TF?\r\n0,ENSG00000000001,TF1,AP-2,Yes\r\n"
               "1,ENSG00000000002.5,TF2,bZIP,Yes\r\n2,ENSG00000000003,NOTTF,None,No\r\n")
HGNC_TXT = ("hgnc_id\tsymbol\tensembl_gene_id\tstatus\nHGNC:1\tTf1\tENSG00000000001\tApproved\n"
            "HGNC:2\tTF2\tENSG00000000002\tApproved\nHGNC:3\tX\t\tApproved\n")


@pytest.fixture
def refs(tmp_path, monkeypatch):
    """Tiny reference files in a fake subproject 24 cache; REFERENCES and the common paths point at them."""
    sp24 = tmp_path / "sp24" / "data" / "r2" / "inputs"
    (sp24 / "annotator_raw").mkdir(parents=True)
    dst = tmp_path / "inputs"
    specs = copy.deepcopy(inputs.REFERENCES)
    _collectri_df().to_parquet(sp24 / specs["collectri"]["source"], index=False, compression="zstd")
    _dorothea_df().to_parquet(sp24 / specs["dorothea"]["source"], index=False, compression="zstd")
    (sp24 / specs["trrust"]["source"]).write_text(TRRUST_TXT)
    (sp24 / specs["lambert"]["source"]).write_bytes(LAMBERT_TXT.encode())
    (sp24 / specs["hgnc"]["source"]).write_text(HGNC_TXT)
    lines = []
    for s in specs.values():
        p = sp24 / s["source"]
        s["sha256"], s["bytes"] = common.sha256_file(p), p.stat().st_size
        s["content_sha256"] = inputs._content_sha256(s, p)
        lines.append(f"{s['sha256']}  inputs/{s['source']}")
    (sp24.parent / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")
    monkeypatch.setattr(inputs, "REFERENCES", specs)
    monkeypatch.setattr(common, "SP24_INPUTS", sp24)
    monkeypatch.setattr(common, "INPUTS", dst)
    monkeypatch.setattr(common, "INPUTS_MANIFEST", dst / "inputs_manifest.json")
    monkeypatch.setattr(common, "LAMBERT_TF", dst / specs["lambert"]["file"])
    monkeypatch.setattr(common, "HGNC_FULL", dst / specs["hgnc"]["file"])
    common.lambert_tfs.cache_clear()
    common.ensembl_to_symbol.cache_clear()
    yield {"sp24": sp24, "dst": dst, "specs": specs}
    common.lambert_tfs.cache_clear()
    common.ensembl_to_symbol.cache_clear()


def _status(res) -> dict:
    return {r["key"]: r["status"] for r in res}


def _write_h5ad(path, n_obs=3, n_vars=2, uuid=IMMUNE_ID, coll=None, title="Tabula Sapiens - Immune"):
    """Minimal AnnData-encoded h5ad: obs/var indices, raw/var, a layer and uns strings, and no X at all."""
    import h5py
    coll = coll or common.CELLXGENE_COLLECTION
    with h5py.File(path, "w") as f:
        f.attrs["encoding-type"] = "anndata"
        for g, n in (("obs", n_obs), ("var", n_vars)):
            grp = f.create_group(g)
            grp.attrs["_index"] = "_index"
            grp.create_dataset("_index", data=np.array([f"{g}{i}".encode() for i in range(n)]))
        rv = f.create_group("raw").create_group("var")
        rv.attrs["_index"] = "_index"
        rv.create_dataset("_index", data=np.array([f"r{i}".encode() for i in range(n_vars + 1)]))
        f.create_group("layers").create_group("decontXcounts")
        uns = f.create_group("uns")
        for k, v in {"schema_version": "7.0.0", "title": title, "organism": "Homo sapiens",
                     "citation": CITATION.format(uuid=uuid, coll=coll)}.items():
            uns.create_dataset(k, data=v)


@pytest.fixture
def h5(tmp_path, monkeypatch):
    """Two fake TS files registered under the names immune and lung; manifest in tmp."""
    a, b = tmp_path / "immune.h5ad", tmp_path / "lung.h5ad"
    _write_h5ad(a, n_obs=5, n_vars=4)
    _write_h5ad(b, n_obs=2, n_vars=4, uuid="40f8b1a3-9f76-4ac4-8761-32078555ed4e", title="Tabula Sapiens - Lung")
    monkeypatch.setattr(common, "TS_H5AD", {"immune": a, "lung": b})
    monkeypatch.setattr(inputs, "REFERENCES", {})                # h5ad rows only in verify()
    monkeypatch.setattr(common, "INPUTS", tmp_path / "inputs")
    monkeypatch.setattr(common, "INPUTS_MANIFEST", tmp_path / "inputs" / "inputs_manifest.json")
    return {"immune": a, "lung": b}


# ----------------------------------------------------------------------------
# Citation parsing
# ----------------------------------------------------------------------------


def test_parse_citation_real_string():
    c = inputs.parse_citation(CITATION.format(uuid=IMMUNE_ID, coll=common.CELLXGENE_COLLECTION))
    assert c["dataset_version_id"] == IMMUNE_ID
    assert c["dataset_version_url"] == f"https://datasets.cellxgene.cziscience.com/{IMMUNE_ID}.h5ad"
    assert c["collection_id"] == common.CELLXGENE_COLLECTION
    assert c["publication_doi"] == common.TS_PUBLICATION_DOI


@pytest.mark.parametrize("bad", ["", "Publication: https://doi.org/10.1126/science.abl4896",
                                 "Dataset Version: https://datasets.cellxgene.cziscience.com/not-a-uuid.h5ad"])
def test_parse_citation_rejects_strings_without_a_version(bad):
    with pytest.raises(ValueError):
        inputs.parse_citation(bad)


# ----------------------------------------------------------------------------
# fetch, manifest, verify
# ----------------------------------------------------------------------------


def test_fetch_copies_checks_and_records(refs):
    res = inputs.fetch()
    assert set(_status(res).values()) == {"ok"}
    man = inputs.read_manifest()
    assert list(man["references"]) == list(inputs.REFERENCES)
    n_rows = {"collectri": 4, "dorothea": 5, "trrust": 3, "lambert": 3, "hgnc": 3}
    for key, spec in refs["specs"].items():
        e = man["references"][key]
        p = refs["dst"] / spec["file"]
        assert p.exists() and common.sha256_file(p) == e["sha256"] == spec["sha256"]
        assert e["bytes"] == spec["bytes"] and e["n_rows"] == n_rows[key]
        assert e["obtained"] == inputs.OBTAINED_COPY and e["verified_by"] == inputs.VERIFIED_BYTES
        assert e["content_sha256"] == e["content_sha256_recorded"] == spec["content_sha256"]
        assert e["source"].endswith(spec["source"]) and "content_note" not in e
        assert e["url"] == spec["url"] and e["access_date"] == spec["access_date"] and e["licence"]
        assert e["role"] == inputs._role(spec)
    r = man["references"]
    assert r["collectri"]["role"]["value"] == common.PRESPECIFIED["shared"]["reference_primary"]
    assert r["dorothea"]["role"]["value"] == common.PRESPECIFIED["shared"]["reference_sensitivities"][0]
    assert r["trrust"]["role"]["value"] == common.PRESPECIFIED["shared"]["reference_sensitivities"][1]
    assert r["lambert"]["role"]["value"] == common.PRESPECIFIED["shared"]["tf_list"]
    assert r["collectri"]["summary"] == {"n_noncomplex_rows": 3, "n_noncomplex_symbol_pairs": 2}
    assert r["dorothea"]["summary"]["n_rows_by_best_level"] == {"A": 2, "B": 1, "C": 1, "D": 1}
    assert r["trrust"]["columns"] == inputs.TRRUST_COLUMNS and r["trrust"]["summary"] == {"n_symbol_pairs": 2}
    assert r["lambert"]["summary"] == {"n_is_tf_yes": 2}
    assert r["hgnc"]["summary"] == {"n_with_ensembl_gene_id": 2}
    assert inputs.verify()["ok"] and inputs.verify(content=True)["ok"]


def test_fetch_is_idempotent(refs):
    inputs.fetch()
    text = common.INPUTS_MANIFEST.read_text()
    res = inputs.fetch()
    assert all(r["status"] == "ok" and r["detail"].startswith("present") for r in res)
    assert common.INPUTS_MANIFEST.read_text() == text


def test_fetch_refuses_a_tampered_source(refs):
    src = refs["sp24"] / refs["specs"]["trrust"]["source"]
    src.write_text(TRRUST_TXT.replace("Activation", "Repression"))
    res = _status(inputs.fetch())
    assert res["trrust"] == "failed" and res["collectri"] == "ok"
    assert not (refs["dst"] / refs["specs"]["trrust"]["file"]).exists()
    assert "trrust" not in inputs.read_manifest()["references"]
    assert inputs.main(["fetch"]) == 1


def test_fetch_refuses_a_disagreeing_subproject_24_record(refs):
    man = refs["sp24"].parent / "MANIFEST.sha256"
    man.write_text(man.read_text() + f"{'0' * 64}  inputs/{refs['specs']['hgnc']['source']}\n")
    assert _status(inputs.fetch())["hgnc"] == "failed"


def test_fetch_never_overwrites_a_present_file_with_another_hash(refs):
    refs["dst"].mkdir()
    p = refs["dst"] / refs["specs"]["lambert"]["file"]
    p.write_text("something else")
    assert _status(inputs.fetch())["lambert"] == "failed"
    assert p.read_text() == "something else"


def test_manifest_round_trip_and_stable_order(refs):
    inputs.fetch()
    man = inputs.read_manifest()
    shuffled = {"h5ad": {}, "references": dict(reversed(list(man["references"].items()))), "about": "x"}
    with inputs._manifest_update() as m:
        m.clear()
        m.update(shuffled)
    assert inputs.read_manifest() == man
    assert json.loads(common.INPUTS_MANIFEST.read_text()) == man


def test_verify_detects_tampering(refs):
    inputs.fetch()
    assert inputs.verify()["ok"] and inputs.main(["verify"]) == 0
    p = refs["dst"] / refs["specs"]["trrust"]["file"]
    p.write_text(TRRUST_TXT.replace("123", "124"))              # same size, other content
    v = inputs.verify()
    assert not v["ok"] and {r["key"]: r["status"] for r in v["rows"]}["trrust"] == "mismatch"
    p.write_text(TRRUST_TXT + "x\n")                              # other size
    assert {r["key"]: r["status"] for r in inputs.verify()["rows"]}["trrust"] == "mismatch"
    assert inputs.main(["verify"]) == 1


def test_verify_missing_files_fail_only_when_required(refs):
    inputs.fetch()
    (refs["dst"] / refs["specs"]["hgnc"]["file"]).unlink()
    v = inputs.verify()
    assert v["ok"] and {r["key"]: r["status"] for r in v["rows"]}["hgnc"] == "missing"
    assert not inputs.verify(require_all=True)["ok"]


def test_verify_flags_stale_entries(refs, monkeypatch):
    inputs.fetch()
    orig = common.PRESPECIFIED
    mod = copy.deepcopy(orig)
    mod["shared"]["tf_list"] = "another list"
    monkeypatch.setattr(common, "PRESPECIFIED", mod)
    st = {r["key"]: r["status"] for r in inputs.verify()["rows"]}
    assert st["lambert"] == "stale" and st["collectri"] == "ok"
    monkeypatch.setattr(common, "PRESPECIFIED", orig)
    assert inputs.verify()["ok"]
    refs["specs"]["hgnc"]["sha256"] = "f" * 64                    # REFERENCES changed after fetch
    assert {r["key"]: r["status"] for r in inputs.verify()["rows"]}["hgnc"] == "stale"


def test_missing_source_without_download_fails_with_a_hint(refs):
    (refs["sp24"] / refs["specs"]["trrust"]["source"]).unlink()
    r = [x for x in inputs.fetch() if x["key"] == "trrust"][0]
    assert r["status"] == "failed" and "--download" in r["detail"]


def _stub_downloads(monkeypatch, payload: dict) -> list:
    """Replace the network download by local bytes (``payload``: url -> bytes); returns the requested urls."""
    calls = []

    def fake_download(url, dest):
        calls.append(url)
        dest.write_bytes(payload[url])
        return {"status": 200, "last_modified": None, "content_length": str(len(payload[url]))}

    monkeypatch.setattr(inputs, "_download", fake_download)
    return calls


def _fresh_clone(refs, keys) -> None:
    """Remove the subproject 24 copies of ``keys`` and its manifest (a clone without subproject 24)."""
    for k in keys:
        (refs["sp24"] / refs["specs"][k]["source"]).unlink()
    (refs["sp24"].parent / "MANIFEST.sha256").unlink()


def _tsv(df: pd.DataFrame) -> bytes:
    return df.to_csv(sep="\t", index=False).encode()


def _leftovers(d) -> list:
    return [q.name for q in d.iterdir() if q.suffix in (".download", ".candidate", ".part")]


def test_download_of_byte_files(refs, monkeypatch):
    """TRRUST as served: same bytes.  Lambert without the index column and with LF line ends: other bytes, same
    table.  HGNC of a newer release: other table, kept as .mismatch and not installed."""
    lam = ("Ensembl ID,HGNC symbol,DBD,Is TF?\nENSG00000000001,TF1,AP-2,Yes\nENSG00000000002.5,TF2,bZIP,Yes\n"
           "ENSG00000000003,NOTTF,None,No\n")
    payload = {inputs.TRRUST_URL: TRRUST_TXT.encode(), inputs.LAMBERT_URL: lam.encode(),
               inputs.HGNC_URL: (HGNC_TXT + "HGNC:4\tNEW\tENSG00000000004\tApproved\n").encode()}
    calls = _stub_downloads(monkeypatch, payload)
    _fresh_clone(refs, ("trrust", "lambert", "hgnc"))
    st = _status(inputs.fetch(download=True))
    assert sorted(calls) == sorted(payload)
    assert st == {"collectri": "ok", "dorothea": "ok", "trrust": "ok", "lambert": "ok", "hgnc": "failed"}
    r = inputs.read_manifest()["references"]
    assert r["trrust"]["obtained"] == inputs.OBTAINED_DOWNLOAD and r["trrust"]["verified_by"] == inputs.VERIFIED_BYTES
    assert r["trrust"]["download"]["status"] == 200 and r["trrust"]["source"] == inputs.TRRUST_URL
    spec = refs["specs"]["lambert"]
    assert r["lambert"]["verified_by"] == inputs.VERIFIED_CONTENT and r["lambert"]["sha256"] != spec["sha256"]
    assert r["lambert"]["content_sha256"] == spec["content_sha256"]
    assert r["lambert"]["download"]["raw_sha256"] == r["lambert"]["sha256"]
    assert inputs.lambert_tfs() == frozenset({"ENSG00000000001", "ENSG00000000002"})
    assert list(inputs.load_lambert().columns) == ["Ensembl ID", "HGNC symbol", "DBD", "Is TF?"]
    st = {x["key"]: x["status"] for x in inputs.verify(content=True)["rows"]}
    assert st == {"collectri": "ok", "dorothea": "ok", "trrust": "ok", "lambert": "ok", "hgnc": "unregistered"}
    h = refs["dst"] / refs["specs"]["hgnc"]["file"]
    assert not h.exists() and h.with_name(h.name + ".mismatch").read_bytes() == payload[inputs.HGNC_URL]
    assert "hgnc" not in r and not _leftovers(refs["dst"])


def test_download_of_omnipath_tables_is_checked_by_content(refs, monkeypatch):
    """The parquet written from a download has other bytes than the reference copy (another pyarrow wrote that),
    so CollecTRI and DoRothEA are installed by table content; the raw CollecTRI response is also compared with
    upstream_raw, while DoRothEA's recorded raw file is a pickle and cannot be compared."""
    payload = {inputs.COLLECTRI_URL: _tsv(_collectri_df().iloc[::-1]),          # the service may reorder rows
               inputs.DOROTHEA_URL: _tsv(_dorothea_df())}
    _stub_downloads(monkeypatch, payload)
    _fresh_clone(refs, ("collectri", "dorothea"))
    sp = refs["specs"]
    sp["collectri"]["sha256"] = sp["dorothea"]["sha256"] = "0" * 64           # copies made by another pyarrow
    sp["collectri"]["upstream_raw"] = {**sp["collectri"]["upstream_raw"],
                                       "sha256": hashlib.sha256(payload[inputs.COLLECTRI_URL]).hexdigest()}
    st = _status(inputs.fetch(download=True))
    assert st["collectri"] == st["dorothea"] == "ok"
    r = inputs.read_manifest()["references"]
    for k in ("collectri", "dorothea"):
        e = r[k]
        assert e["verified_by"] == inputs.VERIFIED_CONTENT and e["obtained"] == inputs.OBTAINED_DOWNLOAD
        assert e["content_sha256"] == sp[k]["content_sha256"] and e["sha256"] != sp[k]["sha256"]
        assert e["download"]["converted"].startswith("zstd parquet") and e["download"]["n_rows"] == e["n_rows"]
        assert e["format"] == "parquet" and pd.read_parquet(refs["dst"] / e["file"]).shape[0] == e["n_rows"]
    assert r["collectri"]["download"]["raw_matches_upstream_raw"] is True
    assert r["dorothea"]["download"]["raw_matches_upstream_raw"] is None
    assert len(inputs.load_collectri()) == 3 and len(inputs.load_dorothea(levels="AB")) == 3
    assert inputs.verify(content=True)["ok"] and not _leftovers(refs["dst"])
    text = common.INPUTS_MANIFEST.read_text()
    assert set(_status(inputs.fetch(download=True)).values()) == {"ok"}       # present now: nothing downloaded
    assert common.INPUTS_MANIFEST.read_text() == text


def test_download_of_another_omnipath_release_is_not_installed(refs, monkeypatch):
    newer = pd.concat([_collectri_df(), _collectri_df().iloc[[0]].assign(target="Q7", target_genesymbol="G7")])
    payload = {inputs.COLLECTRI_URL: _tsv(newer), inputs.DOROTHEA_URL: b"<html>service unavailable</html>\n"}
    _stub_downloads(monkeypatch, payload)
    _fresh_clone(refs, ("collectri", "dorothea"))
    res = {x["key"]: x for x in inputs.fetch(download=True)}
    assert res["collectri"]["status"] == res["dorothea"]["status"] == "failed"
    assert "5 rows" in res["collectri"]["detail"]
    for k, url in (("collectri", inputs.COLLECTRI_URL), ("dorothea", inputs.DOROTHEA_URL)):
        f = refs["dst"] / refs["specs"][k]["file"]
        assert not f.exists() and f.with_name(f.name + ".mismatch.tsv").read_bytes() == payload[url]
    assert {"collectri", "dorothea"}.isdisjoint(inputs.read_manifest()["references"])
    assert not _leftovers(refs["dst"])
    assert inputs.main(["fetch", "--download"]) == 1


def test_a_failed_download_leaves_nothing_behind(refs, monkeypatch):
    import urllib.error
    import urllib.request

    def unreachable(url, timeout=None):
        raise urllib.error.URLError("no network")

    monkeypatch.setattr(urllib.request, "urlopen", unreachable)
    _fresh_clone(refs, ("trrust",))
    res = {x["key"]: x for x in inputs.fetch(download=True)}
    assert res["trrust"]["status"] == "failed" and "no network" in res["trrust"]["detail"]
    assert res["hgnc"]["status"] == "ok"
    assert not _leftovers(refs["dst"]) and not (refs["dst"] / refs["specs"]["trrust"]["file"]).exists()


def test_a_present_file_with_other_bytes_but_the_same_table_is_accepted(refs):
    refs["dst"].mkdir()
    spec = refs["specs"]["dorothea"]
    p = refs["dst"] / spec["file"]
    _dorothea_df().iloc[::-1].to_parquet(p, index=False, compression="snappy")
    assert common.sha256_file(p) != spec["sha256"]
    res = {x["key"]: x for x in inputs.fetch()}
    assert res["dorothea"]["status"] == "ok" and "verified by content" in res["dorothea"]["detail"]
    e = inputs.read_manifest()["references"]["dorothea"]
    assert e["verified_by"] == inputs.VERIFIED_CONTENT and e["obtained"] == inputs.OBTAINED_PRESENT
    assert e["source"] is None and e["sha256"] == common.sha256_file(p)
    text = common.INPUTS_MANIFEST.read_text()
    inputs.fetch()
    assert common.INPUTS_MANIFEST.read_text() == text
    assert inputs.verify(content=True)["ok"] and len(inputs.load_dorothea()) == 5
    spec["content_sha256"] = "f" * 64                                         # REFERENCES changed after fetch
    st = {x["key"]: x["status"] for x in inputs.verify()["rows"]}
    assert st["dorothea"] == "stale" and st["collectri"] == "ok"
    with pytest.raises(inputs.InputHashError):
        inputs.load_dorothea()


def test_export_then_fetch_from_a_directory(refs, tmp_path, monkeypatch):
    inputs.fetch()
    out = tmp_path / "archive" / "inputs"
    assert set(_status(inputs.export(out)).values()) == {"ok"}
    sums = {f: h for h, f in (line.split("  ", 1) for line in (out / "SHA256SUMS").read_text().splitlines())}
    assert sums == {s["file"]: s["sha256"] for s in refs["specs"].values()}
    assert set(_status(inputs.export(out)).values()) == {"ok"}                # idempotent
    # a clone without subproject 24 and without network: everything comes from the exported directory
    shutil.rmtree(refs["sp24"].parent)
    new = tmp_path / "clone" / "inputs"
    monkeypatch.setattr(common, "INPUTS", new)
    monkeypatch.setattr(common, "INPUTS_MANIFEST", new / "inputs_manifest.json")
    monkeypatch.setattr(common, "LAMBERT_TF", new / refs["specs"]["lambert"]["file"])
    monkeypatch.setattr(common, "HGNC_FULL", new / refs["specs"]["hgnc"]["file"])
    assert inputs.main(["fetch"]) == 1                                        # nothing to copy from
    assert inputs.main(["fetch", "--from-dir", str(out)]) == 0
    e = inputs.read_manifest()["references"]["trrust"]
    assert e["obtained"] == inputs.OBTAINED_DIR and e["verified_by"] == inputs.VERIFIED_BYTES
    assert e["source"] == str(out / refs["specs"]["trrust"]["file"])
    assert inputs.verify(require_all=True, content=True)["ok"]
    (out / refs["specs"]["hgnc"]["file"]).write_text("something else")
    assert _status(inputs.export(out))["hgnc"] == "failed"                    # never overwrites another file
    assert inputs.main(["export", "--dest", str(tmp_path / "x"), "--only", "trrust"]) == 0
    assert (tmp_path / "x" / "SHA256SUMS").read_text().split() == [refs["specs"]["trrust"]["sha256"],
                                                                     refs["specs"]["trrust"]["file"]]


def test_verify_content_recomputes_the_table_hash(refs):
    inputs.fetch()
    refs["specs"]["trrust"]["content_sha256"] = "f" * 64
    assert inputs.verify()["ok"]                                              # identical bytes decide
    st = {x["key"]: x["status"] for x in inputs.verify(content=True)["rows"]}
    assert st["trrust"] == "mismatch" and st["hgnc"] == "ok"
    assert inputs.main(["verify", "--content"]) == 1


def test_entries_without_verified_by_are_checked_by_bytes(refs):
    inputs.fetch()
    with inputs._manifest_update() as m:
        for e in m["references"].values():
            e.pop("verified_by")
    assert inputs.verify()["ok"]
    with inputs._manifest_update() as m:
        m["references"]["trrust"]["verified_by"] = "guess"
    assert {x["key"]: x["status"] for x in inputs.verify()["rows"]}["trrust"] == "stale"


def test_table_sha256_identifies_the_table_not_the_file():
    flags = inputs.OMNIPATH_FLAGS + inputs.DOROTHEA_FLAGS
    df = _dorothea_df()
    h = inputs.table_sha256(inputs._normalise(df, flags))
    shuffled = df.iloc[[3, 0, 4, 2, 1], ::-1]                                # other row and column order
    as_text = df.assign(dorothea_coexp=df["dorothea_coexp"].map({True: "True", False: "False"}),
                        is_stimulation=df["is_stimulation"].astype(float))
    for other in (shuffled, as_text):
        assert inputs.table_sha256(inputs._normalise(other, flags)) == h
    for other in (df.iloc[:4], df.rename(columns={"source": "src"}),
                  df.assign(target_genesymbol=["G1", "G2", "G3", "G4", "G6"])):
        assert inputs.table_sha256(inputs._normalise(other, flags)) != h
    c = _collectri_df()
    hc = inputs.table_sha256(inputs._normalise(c))
    assert inputs.table_sha256(inputs._normalise(c.assign(curation_effort=c["curation_effort"].astype(float)))) == hc
    assert inputs.table_sha256(c.assign(references=[np.nan, "CollecTRI:1", "CollecTRI:2", "CollecTRI:3"])) == hc
    # csv quoting keeps cell boundaries
    assert (inputs.table_sha256(pd.DataFrame({"x": ["a,b"], "y": ["c"]}))
            != inputs.table_sha256(pd.DataFrame({"x": ["a"], "y": ["b,c"]})))
    with pytest.raises(ValueError):
        inputs.table_sha256(pd.DataFrame([[1, 2]], columns=["a", "a"]))
    cells = (None, np.nan, pd.NA, True, np.False_, 3, np.int64(3), 3.0, np.float32(0.5), 0.1, "x", "")
    assert [inputs._cell(v) for v in cells] == ["", "", "", "1", "0", "3", "3", "3", "0.5", "0.1", "x", ""]


# ----------------------------------------------------------------------------
# Loaders
# ----------------------------------------------------------------------------


def test_loaders_filter_and_normalise(refs):
    inputs.fetch()
    c = inputs.load_collectri()
    assert len(c) == 3 and not c["source"].str.startswith("COMPLEX:").any()
    assert c["is_stimulation"].dtype == bool and c["references"].isna().sum() == 1
    assert len(inputs.load_collectri(non_complex=False)) == 4
    assert list(inputs.load_collectri(columns=["source_genesymbol"]).columns) == ["source_genesymbol"]
    d = inputs.load_dorothea(levels=("A", "B"))
    assert list(d["dorothea_best_level"]) == ["A", "B", "A"] and d["is_stimulation"].dtype == bool
    assert list(inputs.load_dorothea(levels="AB", exclude_coexp=True)["source_genesymbol"]) == ["TF1", "TF5"]
    assert len(inputs.load_dorothea()) == 5
    with pytest.raises(ValueError):
        inputs.load_dorothea(levels=("E",))
    t = inputs.load_trrust()
    assert list(t.columns) == inputs.TRRUST_COLUMNS and t["pmids"].iloc[1] == "456;789"
    assert list(inputs.load_lambert().columns) == ["Ensembl ID", "HGNC symbol", "DBD", "Is TF?"]
    assert inputs.lambert_tfs() == frozenset({"ENSG00000000001", "ENSG00000000002"})
    assert inputs.ensembl_to_symbol() == {"ENSG00000000001": "TF1", "ENSG00000000002": "TF2"}
    assert list(inputs.load_hgnc(["symbol"]).columns) == ["symbol"]


@pytest.mark.parametrize("key,loader", [
    ("collectri", inputs.load_collectri), ("dorothea", inputs.load_dorothea), ("trrust", inputs.load_trrust),
    ("lambert", inputs.lambert_tfs), ("hgnc", inputs.ensembl_to_symbol), ("hgnc", inputs.load_hgnc)])
def test_loaders_assert_the_manifest_hash(refs, key, loader):
    inputs.fetch()
    p = refs["dst"] / refs["specs"][key]["file"]
    p.write_bytes(p.read_bytes() + b"\n")
    with pytest.raises(inputs.InputHashError):
        loader()


def test_loaders_need_a_registered_present_file(refs):
    with pytest.raises(KeyError):
        inputs.load_trrust()                                      # nothing registered yet
    inputs.fetch()
    (refs["dst"] / refs["specs"]["trrust"]["file"]).unlink()
    with pytest.raises(FileNotFoundError):
        inputs.load_trrust()


# ----------------------------------------------------------------------------
# h5ad registry
# ----------------------------------------------------------------------------


def test_h5ad_registration_reads_metadata_without_x(h5, monkeypatch):
    assert _status(inputs.register_h5ad()) == {"immune": "ok", "lung": "ok"}
    e = inputs.read_manifest()["h5ad"]["immune"]
    assert e["exists"] and e["bytes"] == h5["immune"].stat().st_size
    assert e["dataset_version_id"] == IMMUNE_ID and e["collection_id"] == common.CELLXGENE_COLLECTION
    assert (e["n_obs"], e["n_vars"], e["raw_n_vars"]) == (5, 4, 5)
    assert e["schema_version"] == "7.0.0" and e["title"] == "Tabula Sapiens - Immune"
    assert e["layers"] == ["decontXcounts"] and e["role"]["value"] == "primary"
    assert e["sha256"] == common.sha256_file(h5["immune"]) and "deferred_to" not in e
    assert inputs.verify(h5ad=True)["ok"]
    # an unchanged file keeps its recorded hash (no rehash)
    monkeypatch.setattr(common, "sha256_file", lambda p, chunk=0: pytest.fail("rehashed an unchanged file"))
    inputs.register_h5ad()
    assert inputs.read_manifest()["h5ad"]["immune"]["sha256"] == e["sha256"]


def test_h5ad_tampering_is_detected(h5):
    inputs.register_h5ad()
    with open(h5["lung"], "ab") as fh:
        fh.write(b"\0")
    st = {r["key"]: r["status"] for r in inputs.verify(h5ad=True)["rows"]}
    assert st["lung"] == "mismatch" and st["immune"] == "ok"
    assert inputs.main(["verify", "--h5ad"]) == 1


def test_h5ad_large_files_are_deferred_then_recorded(h5):
    inputs.register_h5ad(hash_limit=1)
    e = inputs.read_manifest()["h5ad"]["immune"]
    assert e["sha256"] is None and e["deferred_to"] == "extract"
    v = inputs.verify(h5ad=True)
    assert v["ok"] and {r["status"] for r in v["rows"] if r["kind"] == "h5ad"} == {"deferred"}
    sha = common.sha256_file(h5["immune"])
    inputs.record_h5ad_sha256("immune", sha)
    e = inputs.read_manifest()["h5ad"]["immune"]
    assert e["sha256"] == sha and e["hashed_by"] == "extract" and "deferred_to" not in e
    assert {r["key"]: r["status"] for r in inputs.verify(h5ad=True)["rows"]}["immune"] == "ok"
    with pytest.raises(inputs.InputHashError):
        inputs.record_h5ad_sha256("immune", "0" * 64)
    inputs.register_h5ad(hash_limit=1)                            # a recorded hash survives re-registration
    assert inputs.read_manifest()["h5ad"]["immune"]["sha256"] == sha
    inputs.register_h5ad(hash_all=True)
    assert inputs.read_manifest()["h5ad"]["lung"]["sha256"] == common.sha256_file(h5["lung"])


def test_h5ad_missing_file_keeps_its_entry(h5, monkeypatch):
    inputs.register_h5ad()
    before = inputs.read_manifest()["h5ad"]["lung"]
    monkeypatch.setattr(common, "TS_H5AD", {**common.TS_H5AD, "lung": h5["lung"].with_name("gone.h5ad")})
    assert _status(inputs.register_h5ad())["lung"] == "missing"
    assert inputs.read_manifest()["h5ad"]["lung"] == before
    assert inputs.main(["h5ad"]) == 1


def test_h5ad_from_another_collection_is_rejected(h5):
    _write_h5ad(h5["lung"], coll="00000000-0000-0000-0000-000000000000")
    assert _status(inputs.register_h5ad())["lung"] == "failed"


def test_h5ad_metadata_of_an_anndata_written_file(tmp_path):
    ad = pytest.importorskip("anndata")
    import scipy.sparse as sp
    a = ad.AnnData(X=sp.csr_matrix(np.ones((3, 2), dtype=np.float32)),
                   obs=pd.DataFrame(index=["c1", "c2", "c3"]), var=pd.DataFrame(index=["g1", "g2"]))
    a.uns["citation"] = CITATION.format(uuid=IMMUNE_ID, coll=common.CELLXGENE_COLLECTION)
    a.uns["schema_version"] = "7.0.0"
    a.uns["title"] = "Tabula Sapiens - Immune"
    a.layers["decontXcounts"] = a.X.copy()
    p = tmp_path / "x.h5ad"
    a.write_h5ad(p)
    m = inputs.h5ad_metadata(p)
    assert (m["n_obs"], m["n_vars"], m["layers"], m["raw_n_vars"]) == (3, 2, ["decontXcounts"], None)
    assert m["dataset_version_id"] == IMMUNE_ID and m["title"] == "Tabula Sapiens - Immune"


# ----------------------------------------------------------------------------
# Decision rows and the committed manifest
# ----------------------------------------------------------------------------


def test_decision_rows_are_valid_and_unique():
    rows = decisions_inputs.rows()
    df = pd.DataFrame([{"module": "inputs", **r} for r in rows])[decisions.COLUMNS]
    assert decisions.validate(df) == []
    assert not {r["id"] for r in rows} & {r["id"] for r in decisions_s0.rows()}
    assert {r["status"] for r in rows} == {"module_design"}


def test_committed_manifest_is_complete_and_current():
    assert common.INPUTS_MANIFEST.exists(), "run: python -m sagmb.data.inputs fetch && ... h5ad"
    man = json.loads(common.INPUTS_MANIFEST.read_text())
    assert list(man["references"]) == list(inputs.REFERENCES)
    for key, spec in inputs.REFERENCES.items():
        e = man["references"][key]
        assert e["file"] == spec["file"] and e["content_sha256"] == spec["content_sha256"], key
        if e["verified_by"] == inputs.VERIFIED_BYTES:
            assert (e["sha256"], e["bytes"]) == (spec["sha256"], spec["bytes"]), key
        else:
            assert e["verified_by"] == inputs.VERIFIED_CONTENT, key
        assert e["role"] == inputs._role(spec)
        assert e["obtained"] in (inputs.OBTAINED_COPY, inputs.OBTAINED_DIR, inputs.OBTAINED_DOWNLOAD,
                                 inputs.OBTAINED_PRESENT)
        assert e["n_rows"] > 0 and e["url"].startswith("http") and e["licence"] and e["access_date"]
    assert man["references"]["collectri"]["summary"]["n_noncomplex_symbol_pairs"] == 41212
    assert list(man["h5ad"]) == list(common.TS_H5AD)
    prefix = {"immune": "e62b0182-", "lung": "40f8b1a3-", "kidney": "65ca6e36-", "immune_subset_20000": "e62b0182-"}
    for name, e in man["h5ad"].items():
        assert e["exists"] and e["dataset_version_id"].startswith(prefix[name])
        assert e["collection_id"] == common.CELLXGENE_COLLECTION and e["schema_version"] == "7.0.0"
        assert e["role"] == inputs._h5ad_role(name)
        # every hash is recorded (the data availability statement cites them); the immune file was hashed
        # with `h5ad --only immune --hash` on 2026-10-26
        assert re.fullmatch(r"[0-9a-f]{64}", e["sha256"] or "") and "deferred_to" not in e, name
    assert man["h5ad"]["immune_subset_20000"]["n_obs"] == 20000


# ----------------------------------------------------------------------------
# Real files (skipped when absent)
# ----------------------------------------------------------------------------


def _real_manifest() -> dict:
    if not common.INPUTS_MANIFEST.exists():
        pytest.skip("no committed manifest")
    return json.loads(common.INPUTS_MANIFEST.read_text())


@pytest.mark.data
def test_real_reference_copies_match_the_manifest():
    man = _real_manifest()
    present = [k for k, e in man["references"].items() if (common.INPUTS / e["file"]).exists()]
    if not present:
        pytest.skip("no reference copies in data/sagmb/inputs (run fetch)")
    v = inputs.verify()
    assert v["ok"], v["rows"]
    assert {r["key"] for r in v["rows"] if r["status"] == "ok"} == set(present)


@pytest.mark.data
def test_real_reference_tables_match_the_recorded_content_hashes():
    man = _real_manifest()
    if not all((common.INPUTS / e["file"]).exists() for e in man["references"].values()):
        pytest.skip("reference copies missing (run fetch)")
    v = inputs.verify(content=True)
    assert v["ok"], v["rows"]


SP24_RAW = common.BW / "subproject_24_multireference_latent_truth_model" / "outputs" / "r2" / "annotators" / "raw"


@pytest.mark.data
def test_a_download_of_the_recorded_collectri_response_installs(tmp_path, monkeypatch):
    """The review case: `fetch --download` on a fresh clone, with the service serving the 2026-10-07 response
    (subproject 24's raw TSV, stubbed in place of the network).  The local pyarrow writes other parquet bytes
    than subproject 24's, so the file is installed by table content; the raw bytes match upstream_raw."""
    spec = inputs.REFERENCES["collectri"]
    raw = SP24_RAW / spec["upstream_raw"]["file"]
    if not raw.exists():
        pytest.skip("subproject 24 raw CollecTRI download not available")

    def fake_download(url, dest):
        assert url == inputs.COLLECTRI_URL
        shutil.copyfile(raw, dest)
        return {"status": 200, "last_modified": None, "content_length": str(raw.stat().st_size)}

    monkeypatch.setattr(inputs, "_download", fake_download)
    monkeypatch.setattr(common, "SP24_INPUTS", tmp_path / "no_sp24")
    monkeypatch.setattr(common, "INPUTS", tmp_path / "inputs")
    monkeypatch.setattr(common, "INPUTS_MANIFEST", tmp_path / "inputs" / "inputs_manifest.json")
    assert _status(inputs.fetch(download=True, keys=["collectri"])) == {"collectri": "ok"}
    e = inputs.read_manifest()["references"]["collectri"]
    assert e["download"]["raw_matches_upstream_raw"] is True
    assert e["download"]["raw_sha256"] == spec["upstream_raw"]["sha256"]
    assert e["content_sha256"] == spec["content_sha256"] and e["n_rows"] == 64516
    # another pyarrow than subproject 24's (22.0.0) writes other bytes: then the table decides
    assert e["verified_by"] == (inputs.VERIFIED_BYTES if e["sha256"] == spec["sha256"] else inputs.VERIFIED_CONTENT)
    assert len(inputs.load_collectri(columns=["source_genesymbol", "target_genesymbol"]).drop_duplicates()) == 41212


@pytest.mark.data
def test_the_dorothea_pickle_has_the_recorded_table():
    """DoRothEA's recorded raw file is the omnipath client's parse of the TSV response; its table hash is the one a
    TSV download of the same response is checked against."""
    spec = inputs.REFERENCES["dorothea"]
    pkl = SP24_RAW / spec["upstream_raw"]["file"]
    if not pkl.exists():
        pytest.skip("subproject 24 DoRothEA pickle not available")
    assert common.sha256_file(pkl) == spec["upstream_raw"]["sha256"]          # checked before unpickling
    with open(pkl, "rb") as fh:
        df = pd.DataFrame(pickle.load(fh))
    assert inputs.table_sha256(inputs._normalise(df, spec["flags"])) == spec["content_sha256"]


@pytest.mark.data
def test_references_agree_with_subproject_24_records():
    rec = inputs.sp24_recorded_hashes()
    if not rec:
        pytest.skip("subproject 24 manifest not available")
    for key, spec in inputs.REFERENCES.items():
        assert rec.get(spec["source"]) == {spec["sha256"]}, key
    js = json.loads((common.SP24_INPUTS / "annotator_raw_inputs.json").read_text())["inputs"]
    for key in ("collectri", "dorothea", "trrust"):
        spec, e = inputs.REFERENCES[key], js[key]
        assert (e["url"], e["portable"]["bytes"]) == (spec["url"], spec["bytes"])
        if key != "trrust":
            assert (e["file"], e["sha256"], e["bytes"]) == tuple(spec["upstream_raw"][k] for k in ("file", "sha256",
                                                                                                    "bytes"))


@pytest.mark.data
def test_real_loaders_reproduce_the_manifest_summaries():
    man = _real_manifest()["references"]
    if not all((common.INPUTS / e["file"]).exists() for e in man.values()):
        pytest.skip("reference copies missing (run fetch)")
    c = inputs.load_collectri(columns=["source_genesymbol", "target_genesymbol"])
    assert len(c) == man["collectri"]["summary"]["n_noncomplex_rows"]
    assert len(c.drop_duplicates()) == man["collectri"]["summary"]["n_noncomplex_symbol_pairs"] == 41212
    d = inputs.load_dorothea(columns=["source_genesymbol"])
    assert len(d) == man["dorothea"]["n_rows"]
    lv = man["dorothea"]["summary"]["n_rows_by_best_level"]
    assert len(inputs.load_dorothea(levels=("A", "B"), columns=["source_genesymbol"])) == lv["A"] + lv["B"]
    assert len(inputs.load_trrust()) == man["trrust"]["n_rows"] == 9396
    assert len(inputs.lambert_tfs()) == man["lambert"]["summary"]["n_is_tf_yes"] == 1639
    assert len(inputs.ensembl_to_symbol()) > 40000


@pytest.mark.data
def test_real_h5ad_files_match_the_manifest():
    man = _real_manifest()["h5ad"]
    present = {n: p for n, p in common.TS_H5AD.items() if p.exists() and n in man}
    if not present:
        pytest.skip("no Tabula Sapiens file present")
    for name, p in present.items():
        e = man[name]
        assert p.stat().st_size == e["bytes"], name
        m = inputs.h5ad_metadata(p)
        assert (m["n_obs"], m["n_vars"], m["dataset_version_id"]) == (e["n_obs"], e["n_vars"],
                                                                        e["dataset_version_id"]), name
        if e.get("sha256") and e["bytes"] < 1_000_000_000:        # hash only the small kidney file here
            assert common.sha256_file(p) == e["sha256"], name
