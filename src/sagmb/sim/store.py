"""Replicate records of one design cell, resumable by replicate index (``sim.run_rules`` (ii), ``sim.streams``).

``sim.run_rules`` (ii): replicate outputs are written per cell to ``<OUT>/sim/<component>/<scenario>/<cell>.parquet``,
one row per replicate, method and test unit (contrast, edge, pair or k), with the decision, p-value, estimate, SE,
df and the status ``'decided'``, ``'untestable'`` or the failure reason, resumable by replicate index; the wall time
and peak memory of each replicate go to ``<cell>.timing.csv``.  ``sim.streams``: a replicate's label never depends on
the process or the execution order, so an interrupted cell resumes with the same draws, and parallelism is across
replicates.

* Record columns (:data:`CORE`): ``replicate`` (int), ``method`` (str), ``unit`` (str, empty for a method without a
  unit), ``decision`` (0, 1 or missing), ``p_value``, ``estimate``, ``se``, ``df`` (float, NaN when missing),
  ``status`` (str), then the extra columns that the caller passes (a scale, an analysis cell, a truth, an interval).
* :class:`Store`: ``<cell>.parquet`` is a folder of part files.  :meth:`Store.write` writes one part per call under
  a temporary name and renames it, so a run can stop at any time: a part exists whole or not at all, and a part left
  under its temporary name is ignored.  Each part records the replicate indices that it completes (a replicate may
  have no row), which :meth:`Store.done` reads without reading a row.  Nothing is loaded to append: parts are
  concatenated only on read (:meth:`Store.read`, with ``columns=`` for a subset; :meth:`Store.iter_parts` for one
  part at a time).  The rows of a batch are typed together and the batches of a cell are not, so an extra column
  may be text in one part and, where no row of a part has a value, float in another: the read joins them, the
  rows of the latter part missing.
* :func:`run`: the run loop of one process.  It calls ``fn(r)`` for every missing replicate index of its shard in
  increasing order and writes a part per batch; two processes take the shards ``(0, 2)`` and ``(1, 2)``.  The wall
  time and the peak memory of each replicate are kept with the part (:meth:`Store.timing`,
  :meth:`Store.write_timing`).

The folder can also be read as it stands with ``pandas.read_parquet`` (unsorted).
"""
from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Callable, Iterable, Iterator

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from sagmb.sim import labels

CORE = ("replicate", "method", "unit", "decision", "p_value", "estimate", "se", "df", "status")
FLOATS = ("p_value", "estimate", "se", "df")
DECIDED = "decided"                    # the method returned a decision
UNTESTABLE = "untestable"              # the component's testability rule leaves the replicate out
# any other status is the failure reason of the method (a failed fit, a non-finite statistic)

_TYPES = {"replicate": pa.int64(), "method": pa.string(), "unit": pa.string(), "decision": pa.int8(),
          "p_value": pa.float64(), "estimate": pa.float64(), "se": pa.float64(), "df": pa.float64(),
          "status": pa.string()}
_META = b"sagmb_part"
_PANDAS_TYPES = {pa.int8(): pd.Int8Dtype()}
_SORT = ["replicate", "method", "unit"]


# ----------------------------------------------------------------------------
# Record tables
# ----------------------------------------------------------------------------


def _strings(col: pd.Series, name: str, blank: bool) -> np.ndarray:
    vals = col.astype(object).to_numpy()
    missing = pd.isna(vals)
    if blank:
        vals = np.where(missing, "", vals)
    elif missing.any():
        raise ValueError(f"column {name!r} has a missing value")
    if not all(isinstance(v, str) for v in vals):
        raise TypeError(f"column {name!r} holds strings")
    if not blank and not all(vals):
        raise ValueError(f"column {name!r} has an empty value")
    return vals


def _decisions(col: pd.Series) -> pd.arrays.IntegerArray:
    vals = pd.to_numeric(col.astype(object).where(~pd.isna(col), np.nan), errors="raise").to_numpy(dtype=float)
    missing = np.isnan(vals)
    if not np.all(missing | (vals == 0) | (vals == 1)):
        raise ValueError("a decision is 0, 1 or missing")
    return pd.arrays.IntegerArray(np.where(missing, 0, vals).astype(np.int8), missing)


def records(rows) -> pd.DataFrame:
    """The record table of ``rows`` (a list of dicts or a DataFrame): the core columns typed and first, then the
    extra columns in their order.  ``replicate``, ``method`` and ``status`` are required; ``unit`` defaults to the
    empty string, ``decision`` to missing and the float columns to NaN."""
    df = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame.from_records(list(rows))
    df = df.reset_index(drop=True)
    n = len(df)
    for c in ("replicate", "method", "status"):
        if c not in df.columns:
            if n:
                raise ValueError(f"records need the column {c!r}")
            df[c] = pd.Series([], dtype=object)
    rep = pd.to_numeric(df["replicate"], errors="raise").to_numpy(dtype=float)
    if not np.all(np.isfinite(rep)) or np.any(rep != np.round(rep)) or np.any(rep < 0):
        raise ValueError("a replicate index is a non-negative integer")
    df["replicate"] = rep.astype(np.int64)
    df["method"] = _strings(df["method"], "method", blank=False)
    df["unit"] = _strings(df["unit"], "unit", blank=True) if "unit" in df.columns else ""
    df["decision"] = _decisions(df["decision"]) if "decision" in df.columns else \
        pd.arrays.IntegerArray(np.zeros(n, dtype=np.int8), np.ones(n, dtype=bool))
    for c in FLOATS:
        df[c] = pd.to_numeric(df[c], errors="raise").to_numpy(dtype=float, na_value=np.nan) if c in df.columns \
            else np.nan
    df["status"] = _strings(df["status"], "status", blank=False)
    return df[list(CORE) + [c for c in df.columns if c not in CORE]]


def _pandas(table: pa.Table, categories: bool) -> pd.DataFrame:
    return table.to_pandas(types_mapper=_PANDAS_TYPES.get, strings_to_categorical=categories)


def _number(kind: pa.DataType) -> bool:
    return pa.types.is_floating(kind) or pa.types.is_integer(kind) or pa.types.is_null(kind)


def _without_value(column: pa.ChunkedArray) -> bool:
    """True for a float column in which every entry is missing or NaN."""
    return bool(np.isnan(column.to_numpy()).all())


def _joinable(tables: list[pa.Table]) -> list[pa.Table]:
    """The tables of the parts, ready to be joined: an extra column that one part holds as text or as booleans
    and another part as floats without a single value (NaN in every row of that part, which a batch types as
    float) is given the null type in the latter, so that its rows are missing in the joined table.  A float column
    that holds a number in a part where another part holds text stays as it is (the join then fails: the column
    has two meanings)."""
    kinds: dict[str, set] = {}
    for table in tables:
        for f in table.schema:
            kinds.setdefault(f.name, set()).add(f.type)
    mixed = [name for name, found in kinds.items() if name not in _TYPES
             and any(pa.types.is_floating(k) for k in found) and not all(_number(k) for k in found)]
    if not mixed:
        return tables
    out = []
    for table in tables:
        for name in mixed:
            i = table.schema.get_field_index(name)
            if i >= 0 and pa.types.is_floating(table.schema.field(i).type) and _without_value(table.column(i)):
                table = table.set_column(i, name, pa.nulls(len(table)))
        out.append(table)
    return out


# ----------------------------------------------------------------------------
# The store of one cell
# ----------------------------------------------------------------------------


class Store:
    """The replicate records of the design cell ``label`` under ``root`` (``<OUT>/sim``).

    ``label`` is the label of a dataset cell without ``'.rep<r>'`` (``labels.cell_label``).  The folder is
    ``root/<component>/<scenario>/<cell>.parquet``; a cell whose label omits the scenario (``arm=...``) lies
    directly under the component folder, and a design with a single cell is named by its scenario token.
    """

    def __init__(self, root, label: str):
        p = labels.parse(label)
        if p.kind or p.suffix:
            raise ValueError(f"a store is named by the label of a cell, without '.rep<r>': {label!r}")
        folder = Path(root) / p.component
        if p.scenario and p.cell:
            folder = folder / p.scenario
        self.label = label
        self.name = p.cell or p.scenario
        self.path = folder / f"{self.name}.parquet"
        self._footers: dict[str, dict] = {}

    # -- parts --------------------------------------------------------------------------------------------------
    def _footer(self, path: Path) -> dict:
        if path.name not in self._footers:
            meta = pq.read_metadata(path).metadata or {}
            if _META not in meta:
                raise ValueError(f"{path} is not a part file of a record store")
            self._footers[path.name] = json.loads(meta[_META])
        return self._footers[path.name]

    def parts(self) -> list[Path]:
        """The part files, by their first replicate index.  Files under a temporary name are not parts."""
        if not self.path.is_dir():
            return []
        return sorted(self.path.glob("part-*.parquet"), key=lambda p: (self._footer(p)["replicates"][0], p.name))

    def done(self) -> set[int]:
        """The replicate indices that the parts complete.  A replicate in two parts is an error."""
        seen: dict[int, str] = {}
        for p in self.parts():
            for r in self._footer(p)["replicates"]:
                if r in seen:
                    raise ValueError(f"replicate {r} of {self.label} is in two parts: {seen[r]} and {p.name}")
                seen[r] = p.name
        return set(seen)

    def write(self, replicates: Iterable[int], rows, timing: dict | None = None) -> Path:
        """Write the rows of the completed ``replicates`` as one part file and return its path.

        ``rows`` is a list of dicts or a DataFrame (:func:`records`); every row belongs to one of ``replicates``,
        and a replicate may have no row.  A replicate that a part already holds is refused.  ``timing`` maps a
        replicate to its ``(wall seconds, peak RSS in bytes)``.  The part is written under a temporary name and
        renamed, sorted by replicate, method and unit.
        """
        reps = sorted(int(r) for r in replicates)
        if not reps or reps[0] < 0 or len(set(reps)) != len(reps):
            raise ValueError("a part completes at least one replicate, each named once")
        again = sorted(self.done().intersection(reps))
        if again:
            raise ValueError(f"replicates already stored for {self.label}: {again[:10]}")
        df = records(rows)
        stray = sorted(set(df["replicate"].unique().tolist()) - set(reps))
        if stray:
            raise ValueError(f"rows of replicates that the part does not complete: {stray[:10]}")
        df = df.sort_values(_SORT, kind="stable", ignore_index=True)
        meta = {"label": self.label, "replicates": reps}
        if timing is not None:
            meta["wall_seconds"] = [float(timing[r][0]) for r in reps]
            meta["peak_rss"] = [int(timing[r][1]) for r in reps]
        table = pa.Table.from_arrays([pa.Array.from_pandas(df[c], type=_TYPES.get(c)) for c in df.columns],
                                     names=[str(c) for c in df.columns])
        table = table.replace_schema_metadata({_META: json.dumps(meta).encode()})
        name = f"part-{reps[0]:06d}-{reps[-1]:06d}-n{len(reps)}.parquet"
        final, tmp = self.path / name, self.path / f"_tmp.{name}"
        self.path.mkdir(parents=True, exist_ok=True)
        if final.exists():
            raise FileExistsError(f"{final} exists")
        pq.write_table(table, tmp, compression="zstd")
        os.replace(tmp, final)
        self._footers[name] = meta
        return final

    # -- reading ------------------------------------------------------------------------------------------------
    def _tables(self, columns: Iterable[str] | None) -> Iterator[pa.Table]:
        want = None if columns is None else list(dict.fromkeys(columns))
        for path in self.parts():
            cols = None if want is None else [c for c in want if c in pq.read_schema(path).names]
            yield pq.read_table(path, columns=cols)

    def iter_parts(self, columns: Iterable[str] | None = None, categories: bool = False) -> Iterator[pd.DataFrame]:
        """The records one part at a time, each sorted by replicate, method and unit; ``columns`` selects columns
        (one that a part does not have is left out of that part), and ``categories`` reads the string columns as
        pandas categories, which saves memory in a cell with many rows."""
        for table in self._tables(columns):
            yield _pandas(table, categories)

    def read(self, columns: Iterable[str] | None = None, categories: bool = False) -> pd.DataFrame:
        """One table of the records of every part, sorted by replicate, then method and unit (code-point order).

        ``columns`` selects columns (the table is sorted in the same way).  With ``categories`` the string
        columns are pandas categories: group them with ``observed=True``.  An extra column that a part does not
        have, or holds without a value in any of its rows, is missing in the rows of that part, whatever the type
        of the column in the other parts.  A cell too large for memory is read with :meth:`iter_parts`.
        """
        self.done()                                           # a replicate in two parts is an error
        want = None if columns is None else list(dict.fromkeys(columns))
        cols = want if want is None or "replicate" in want else ["replicate"] + want
        tables = _joinable(list(self._tables(cols)))
        df = _pandas(pa.concat_tables(tables, promote_options="permissive"), categories) if tables else records([])
        if want is not None:
            missing = [c for c in want if c not in df.columns]
            if missing:
                raise KeyError(f"no part of {self.label} has the columns {missing}")
        # each part is sorted by method and unit within replicate, and a replicate lies in one part
        df = df.sort_values("replicate", kind="stable", ignore_index=True)
        return df if want is None else df[want]

    # -- timing -------------------------------------------------------------------------------------------------
    def timing(self) -> pd.DataFrame:
        """``replicate``, ``wall_seconds`` and ``peak_rss`` (bytes) of the stored replicates, by replicate; NaN
        for a replicate written without timing."""
        rows = []
        for p in self.parts():
            f = self._footer(p)
            n = len(f["replicates"])
            rows.extend(zip(f["replicates"], f.get("wall_seconds", [np.nan] * n), f.get("peak_rss", [np.nan] * n)))
        out = pd.DataFrame(rows, columns=["replicate", "wall_seconds", "peak_rss"])
        return out.sort_values("replicate", ignore_index=True)

    def write_timing(self, path=None) -> Path:
        """Write :meth:`timing` as ``<cell>.timing.csv`` beside the record folder (or to ``path``)."""
        path = Path(path) if path is not None else self.path.with_name(f"{self.name}.timing.csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.timing().to_csv(path, index=False, lineterminator="\n")
        return path


# ----------------------------------------------------------------------------
# The run loop
# ----------------------------------------------------------------------------


def _peak_rss() -> int:
    """Peak resident memory of this process so far, in bytes (macOS reports bytes, Linux kilobytes)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak) if sys.platform == "darwin" else int(peak) * 1024


def _rows(out, r: int):
    """The rows that ``fn(r)`` returned, with their replicate index: a list of dicts, or a typed DataFrame."""
    if isinstance(out, pd.DataFrame):
        if "replicate" not in out.columns:
            out = out.assign(replicate=r)
        rows, given = records(out), out["replicate"].tolist()
    else:
        rows = [{"replicate": r, **row} for row in out]
        given = [row["replicate"] for row in rows]
    if any(g != r for g in given):
        raise ValueError(f"fn({r}) returned rows of another replicate")
    return rows


def _batch(chunks: list) -> pd.DataFrame | list:
    """One table of the rows of a batch.  Rows given as dicts are typed together, so that a value missing in
    every row of one replicate does not change the type of its column."""
    dicts = [row for c in chunks if isinstance(c, list) for row in c]
    frames = [records(dicts)] if dicts else []
    frames += [c for c in chunks if isinstance(c, pd.DataFrame) and len(c)]
    if len(frames) > 1:
        return pd.concat(frames, ignore_index=True)
    return frames[0] if frames else []


def run(store: Store, R: int, fn: Callable[[int], object], shard: tuple[int, int] = (0, 1), batch: int = 50,
        stop: Callable[[], bool] | None = None) -> int:
    """Run the missing replicates of one shard of a cell and return how many were run.

    ``fn(r)`` returns the rows of replicate ``r`` (a list of dicts without ``replicate``, or a DataFrame); it
    draws from the streams of its dataset label, so a replicate gives the same rows in any run and any order.
    The loop takes every replicate index ``r < R`` with ``r % n == i``, ``shard = (i, n)``, that no part holds,
    in increasing order, and writes one part per ``batch`` replicates.  ``stop()`` is asked before each
    replicate; when it is true the finished replicates are written and the loop returns.  If ``fn`` raises, the
    finished replicates are written before the error is passed on.  A killed process loses at most one batch.
    The wall time of ``fn(r)`` (monotonic clock) and the peak memory of the process after it are stored.
    """
    i, n = shard
    if not (isinstance(n, int) and isinstance(i, int) and 0 <= i < n):
        raise ValueError(f"shard (i, n) needs 0 <= i < n, not {shard!r}")
    if batch < 1:
        raise ValueError("batch is at least 1")
    done = store.done()
    reps: list[int] = []
    chunks: list = []
    timing: dict[int, tuple[float, int]] = {}

    def flush() -> None:
        if not reps:
            return
        r_, c_, t_ = list(reps), list(chunks), dict(timing)
        reps.clear()
        chunks.clear()
        timing.clear()
        store.write(r_, _batch(c_), t_)

    count = 0
    try:
        for r in range(i, int(R), n):
            if r in done:
                continue
            if stop is not None and stop():
                break
            t0 = time.monotonic()
            out = fn(r)
            wall = time.monotonic() - t0
            chunks.append(_rows(out, r))
            reps.append(r)
            timing[r] = (wall, _peak_rss())
            count += 1
            if len(reps) >= batch:
                flush()
    finally:
        flush()
    return count
