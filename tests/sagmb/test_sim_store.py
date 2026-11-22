"""Tests of the replicate record store (``sagmb.sim.store``).

Every record is written by hand, as a fixed function of the replicate index; nothing is simulated.

* the folder of a cell follows its label; a written part reads back typed and sorted by replicate, method and unit;
* write, stop, resume gives the same table as an uninterrupted run, also after an error inside a replicate;
* two shards cover every replicate once; a part left under its temporary name is ignored;
* parts whose extra columns differ in type (no value in one part, text or a boolean in another) read as one table;
* a duplicate replicate, a stray row and a malformed record are refused.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_store.py``
"""
from __future__ import annotations

import math
import shutil

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from sagmb.sim import labels as L
from sagmb.sim import store as S

CELL_ID = "J=8,nbar=200,tau=0.05,rho0=0.3,pair=median"
CELL = L.cell_label("cond", "s0", CELL_ID)
R = 23


def rows_of(r: int) -> list[dict]:
    """Hand-made rows of replicate r: two methods by two units, not in sorted order.  Replicate 5 is untestable,
    method M0b fails in replicate 9, and replicate 11 has no row."""
    if r == 11:
        return []
    out = []
    for method in ("M2-O contrast t", "M0b"):
        for unit in ("state 2", "state 1"):
            status = "untestable" if r == 5 else "non-finite statistic" if r == 9 and method == "M0b" else "decided"
            ok = status == "decided"
            out.append({"method": method, "unit": unit, "decision": int(r % 4 == 0) if ok else None,
                        "p_value": (r + 1) / 100 if ok else None, "estimate": 0.1 * r, "se": 0.5, "df": 7.25,
                        "status": status, "scale": "O"})
    return out


def expected() -> pd.DataFrame:
    rows = [{"replicate": r, **row} for r in range(R) for row in rows_of(r)]
    return S.records(rows).sort_values(["replicate", "method", "unit"], kind="stable", ignore_index=True)


def full(tmp_path) -> S.Store:
    st = S.Store(tmp_path / "full", CELL)
    assert S.run(st, R, rows_of, batch=5) == R
    return st


def test_folder_follows_the_label(tmp_path):
    assert S.Store(tmp_path, CELL).path == tmp_path / "cond" / "s0" / f"{CELL_ID}.parquet"
    assert S.Store(tmp_path, "sim.cond.arm=null").path == tmp_path / "cond" / "arm=null.parquet"
    assert S.Store(tmp_path, "sim.leadlag.core").path == tmp_path / "leadlag" / "core.parquet"
    plasmode = S.Store(tmp_path, L.cell_label("leadlag", "plasmode.B_plasma", "link=hill02,delta=0.05"))
    assert plasmode.path == tmp_path / "leadlag" / "plasmode.B_plasma" / "link=hill02,delta=0.05.parquet"
    with pytest.raises(ValueError):
        S.Store(tmp_path, CELL + ".rep0017")
    empty = S.Store(tmp_path, CELL)
    assert empty.done() == set() and list(empty.read().columns) == list(S.CORE) and len(empty.read()) == 0


def test_write_then_read_typed_and_sorted(tmp_path):
    st = full(tmp_path)
    df = st.read()
    pd.testing.assert_frame_equal(df, expected())
    assert list(df.columns) == list(S.CORE) + ["scale"]
    assert df["replicate"].dtype == np.int64 and str(df["decision"].dtype) == "Int8" and df["p_value"].dtype == float
    assert df.loc[df["replicate"] == 5, "decision"].isna().all() and df["decision"].dropna().isin([0, 1]).all()
    assert st.done() == set(range(R)) and 11 not in set(df["replicate"])      # replicate 11 is done without a row
    assert len(st.parts()) == 5 and len(pd.read_parquet(st.path)) == len(df)  # the folder is a parquet dataset
    # a subset of the columns, one part at a time, and string columns as categories
    pd.testing.assert_frame_equal(st.read(columns=["method", "p_value"]), df[["method", "p_value"]])
    parts = list(st.iter_parts(columns=["replicate", "unit"]))
    assert len(parts) == 5 and sum(len(p) for p in parts) == len(df)
    assert parts[0].to_dict("list") == df.loc[df["replicate"] < 5, ["replicate", "unit"]].to_dict("list")
    strings = ("method", "unit", "status", "scale")
    cat = st.read(categories=True)
    assert all(isinstance(cat[c].dtype, pd.CategoricalDtype) for c in strings)
    pd.testing.assert_frame_equal(cat.astype({c: object for c in strings}), df)
    # wall time and peak memory per replicate
    t = st.timing()
    assert t["replicate"].tolist() == list(range(R)) and (t["wall_seconds"] >= 0).all() and (t["peak_rss"] > 1e6).all()
    path = st.write_timing()
    assert path == st.path.with_name(f"{CELL_ID}.timing.csv")
    assert path.read_text().splitlines()[0] == "replicate,wall_seconds,peak_rss"


def test_stop_and_resume_give_the_table_of_an_uninterrupted_run(tmp_path):
    reference = full(tmp_path).read()
    st = S.Store(tmp_path / "resumed", CELL)
    calls: list[int] = []

    def fn(r):
        calls.append(r)
        return rows_of(r)

    def failing(r):
        if r == 13:
            raise RuntimeError("stop here")
        return fn(r)

    assert S.run(st, R, fn, batch=5, stop=lambda: len(calls) >= 7) == 7      # stopped inside the second batch
    assert st.done() == set(range(7)) and calls == list(range(7))
    with pytest.raises(RuntimeError):
        S.run(st, R, failing, batch=5)
    assert st.done() == set(range(13))                                        # the finished replicates were written
    again = S.Store(tmp_path / "resumed", CELL)                               # a new process
    assert S.run(again, R, fn, batch=5) == R - 13 and calls == list(range(R))  # each replicate ran once, in order
    assert S.run(again, R, fn, batch=5) == 0
    pd.testing.assert_frame_equal(again.read(), reference)


def test_two_shards_cover_every_replicate_once(tmp_path):
    reference = full(tmp_path).read()
    a, b = S.Store(tmp_path / "shards", CELL), S.Store(tmp_path / "shards", CELL)
    ran: list[int] = []

    def fn(r):
        ran.append(r)
        return pd.DataFrame(rows_of(r)) if r % 3 == 0 else rows_of(r)         # a table or a list of rows

    assert S.run(b, R, fn, shard=(1, 2), batch=4, stop=lambda: len(ran) >= 3) == 3
    assert S.run(a, R, fn, shard=(0, 2), batch=4) == 12 and S.run(b, R, fn, shard=(1, 2), batch=4) == 8
    assert sorted(ran) == list(range(R)) and a.done() == set(range(R))
    pd.testing.assert_frame_equal(S.Store(tmp_path / "shards", CELL).read(), reference)
    with pytest.raises(ValueError):
        S.run(a, R, fn, shard=(2, 2))


def test_part_under_its_temporary_name_is_ignored(tmp_path):
    st = full(tmp_path)
    reference = st.read()
    first = st.parts()[0]
    shutil.copy(first, st.path / ("_tmp." + first.name))                     # a whole part that was never renamed
    (st.path / "_tmp.part-000100-000104-n5.parquet").write_bytes(b"PAR1 cut short")
    fresh = S.Store(tmp_path / "full", CELL)
    assert fresh.done() == set(range(R)) and len(fresh.parts()) == 5
    pd.testing.assert_frame_equal(fresh.read(), reference)
    assert len(pd.read_parquet(st.path)) == len(reference)


def test_duplicate_replicates_and_stray_rows_are_refused(tmp_path):
    st = S.Store(tmp_path, CELL)
    st.write([0, 1], [{"replicate": r, **row} for r in (0, 1) for row in rows_of(r)])
    for reps in ([1, 2], [3, 3], []):
        with pytest.raises(ValueError):
            st.write(reps, [])
    with pytest.raises(ValueError, match="does not complete"):
        st.write([8], [{"replicate": 7, **rows_of(7)[0]}])
    st.write([2], [])                                                         # a replicate without a row
    assert st.done() == {0, 1, 2}
    shutil.copy(st.parts()[0], st.path / "part-000000-000001-n9.parquet")     # the same replicates in a second part
    for call in (S.Store(tmp_path, CELL).done, S.Store(tmp_path, CELL).read):
        with pytest.raises(ValueError, match="two parts"):
            call()


def test_parts_whose_extra_columns_differ_in_type_are_joined(tmp_path):
    """``sim.run_rules`` (ii): the records of a cell are 'resumable by replicate index', so a column that has no
    value in any row of one batch and text (or a boolean, or a number) in another batch must read as one column."""
    row = {"method": "M0b", "status": "decided", "decision": 1}
    values = {0: (math.nan, math.nan, math.nan, math.nan), 1: ("text", True, 2.5, math.nan),
              2: (None, None, None, math.nan), 3: ("more", False, 7, math.nan)}
    names = ("reason", "flag", "number", "empty")

    def rows(r):
        return [row | dict(zip(names, values[r]))]

    def check(df):
        assert df["replicate"].tolist() == [0, 1, 2, 3]
        assert df["reason"].tolist() == [None, "text", None, "more"]            # missing, never the text 'nan'
        assert df["flag"].tolist() == [None, True, None, False]
        assert df["number"].dtype == float and df["number"].tolist()[1::2] == [2.5, 7.0]
        assert np.isnan(df["number"].to_numpy()[::2]).all()
        assert df["empty"].dtype == float and df["empty"].isna().all()         # NaN in every part: still floats

    one = S.Store(tmp_path / "one", CELL)                                       # one part per replicate
    for r in range(4):
        one.write([r], [{"replicate": r} | rows(r)[0]])
    schemas = [pq.read_schema(p) for p in one.parts()]
    assert [str(s.field("reason").type) for s in schemas] == ["double", "string", "null", "string"]
    check(one.read())
    assert one.read(columns=["reason", "replicate"])["reason"].tolist() == [None, "text", None, "more"]
    # through the run loop: the rows of a batch are typed together, the batches of a cell are not
    two = S.Store(tmp_path / "two", CELL)
    quiet = {0: values[0], 1: values[2], 2: values[1], 3: values[3]}            # replicates 0-1 without a value
    assert S.run(two, 4, lambda r: [row | dict(zip(names, quiet[r]))], batch=2) == 4
    assert two.read()["reason"].tolist() == [None, None, "text", "more"]
    assert two.read()["flag"].tolist() == [None, None, True, False]
    # a float column with a number in one part and text in another has two meanings: the read says so
    bad = S.Store(tmp_path / "bad", CELL)
    bad.write([0], [{"replicate": 0, "reason": 1.5} | row])
    bad.write([1], [{"replicate": 1, "reason": "text"} | row])
    with pytest.raises(pa.ArrowTypeError):
        bad.read()


def test_records_are_typed_and_checked():
    df = S.records([{"replicate": 3, "method": "M0b", "status": "decided", "decision": True, "p_value": None},
                    {"replicate": 3, "method": "M2-O", "status": "untestable", "unit": None, "extra": 2.5}])
    assert list(df.columns) == list(S.CORE) + ["extra"] and df["unit"].tolist() == ["", ""]
    assert df["decision"].tolist()[0] == 1 and df["decision"].isna().tolist() == [False, True]
    assert np.isnan(df["p_value"]).all() and np.isnan(df["df"]).all()
    good = {"replicate": 0, "method": "m", "status": "decided"}
    for bad in ({"decision": 2}, {"method": None}, {"status": 3}, {"replicate": 1.5}, {"p_value": "small"}):
        with pytest.raises((TypeError, ValueError)):
            S.records([{**good, **bad}])
    with pytest.raises(ValueError, match="need the column"):
        S.records([{"replicate": 0, "method": "m"}])
