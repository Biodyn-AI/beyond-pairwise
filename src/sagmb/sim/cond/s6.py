"""Scenario S6 of the C1 simulation study: cluster-then-test.

A replicate dataset of ``generator.draw`` holds 200 genes (the pair a, b; 48 marker genes, 12 per true state; 150
background genes) in the cells of J = 16 donors per true state and 4 true states.  The cells are clustered, the
clusters are used as states, and the pair is tested with M2 on scale O between these states.  The same replicate is
tested with its true states (the oracle).  The difference between the two rejection rates is the cluster-then-test
artefact.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``):

* ``sim.cond_s6``: clustering: all cells of the replicate pooled, x = log1p CP10k over the 200 genes, each gene
  standardised, PCA to 10 components (exact SVD), k-means with k = 4 (n_init = 10, stream ``<data stream>.kmeans``)
  on all 200 genes (arm 'with') or on the 198 genes without a and b (arm 'without'); states = clusters, units =
  donor x cluster with >= 50 cells, edge-states with >= 8 donors with a unit; M2-O on the pair with the cluster
  states, contrast of the cluster with the largest overlap with true state 1 (Hungarian matching on cell overlap),
  and, in the same replicate, with the true states (oracle); the metrics.
* ``sim.cond_generator``: the dataset; the sub-streams ``kmeans`` and ``jk`` of a replicate.
* ``cond.scales``, ``cond.unit_variance``, ``cond.eligibility``, ``cond.stage2``: the analysis, through
  ``replicate.Units``, ``replicate.stage2_scale`` and ``replicate.m2_records``; ``shared.block_min_cells`` and
  ``shared.block_gene_detection`` for a unit; ``shared.log_transform`` for CP10k.
* ``sim.cond_truth``: the true scale-O contrast of the oracle states (``truth.truth``).
* ``sim.cond_metrics``, ``shared.mc_interval``, ``sim.replicate_policy``: the rows of ``sim_cond_cluster``: the
  rejection rates with cluster and with oracle states; the oracle rate with its Bradley label (Delta_ab = 0, true
  delta 0) or its band label next to its true delta (Delta_ab = 1.0); the cluster rate without truth and without
  label; their paired difference within replicates with the replicate-clustered interval
  mean +- 1.96 SD / sqrt(R) and the three-way label; the misclassification rate; the within-cluster against the
  within-true-state correlation.

Entry points: :func:`prepare` (the parameters of the eight cells and their stored truths), :func:`replicate` (one
replicate of a cell as record rows) and :func:`tables` (the rows of ``sim_cond_cluster``).

Records of a replicate: the ``dataset`` row; a ``clustering`` row (``misclassification``, the share of cells whose
cluster is not the one matched to their true state; ``misclass_state1``, the same among the cells of true state 1;
``contamination_1``, the share of the cells of the cluster matched to true state 1 that have another true state;
``cluster_units``, ``small_groups`` and ``small_cells``, the units of the cluster analysis and the donor x cluster
groups below 50 cells with their cells; ``z_cluster``, ``z_true``, ``z_cluster_1`` and ``z_true_1``, the mean scale-O
z over the units of every cluster, of every true state, of the cluster matched to true state 1 and of true state 1);
and for each of the analyses ``cluster`` and ``oracle`` the M2-O rows of ``replicate.m2_records`` (``units``,
``state 1``, ``omnibus``).  In the cluster analysis the code of a state is the true state that its cluster is
matched to, so ``state 1`` is the contrast that the key names; its ``units`` row also holds ``unit_donors_<k>``,
the donors with a unit in cluster k before the rule of 8 donors.

Readings, where the texts are silent: the library of CP10k is the generator's (the 200 gene counts and Z); a gene is
standardised with the SD of divisor n - 1; k-means is that of scikit-learn (k-means++ starts, Lloyd), seeded by an
integer drawn from the stream and run on one thread; a cluster unit has no cell cap, needs 50 cells and must pass
the detection rule for both genes; an edge-state needs 8 donors with such a unit; the jackknife allocations of the
cluster units come from ``<data stream>.jk.cluster`` and those of the true-state units from ``<data stream>.jk``;
the oracle is the plain M2 path of the cell-level scenarios on the true states; the paired difference uses the
replicates in which both tests are decided; the misclassification rate of a cell is the mean over replicates, with
the replicate-bootstrap percentile interval of a mean of bounded values.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from sagmb import common
from sagmb.cond import stats as S
from sagmb.cond import unit as U
from sagmb.sim import summary
from sagmb.sim.cond import calibrate as C
from sagmb.sim.cond import design as D
from sagmb.sim.cond import generator as G
from sagmb.sim.cond import replicate as R
from sagmb.sim.cond import tables as T
from sagmb.sim.cond import truth as TR
from sagmb.sim.store import DECIDED, Store

SCENARIO = "s6"
N_COMPONENTS = 10                     # principal components
N_CLUSTERS = 4                        # k of k-means
N_INIT = 10                           # starts of k-means
MIN_CELLS = R.BLOCK_MIN               # cells of a donor x cluster unit
MIN_DONORS = 8                        # donors with a unit that make a cluster an edge-state
ALPHA = float(common.PRESPECIFIED["shared"]["alpha"])
METHOD, SCALE = "M2-O", "O"
CLUSTER, ORACLE = "cluster", "oracle"
CLUSTERING = "clustering"
PAIRED = "cluster minus oracle"       # the paired difference of the two rejection indicators of the contrast t
MISCLASSIFICATION = "misclassification"
WITHIN = "within-state correlation"
TABLE = D.TABLES[SCENARIO]
_COMP = T.COLUMNS["sim_cond_comp"]    # the layout of a table with two analyses per cell, without its scale-L columns
EXTRA = ["n_dropped", "z_cluster", "z_true", "r_cluster", "r_true", "misclass_state1", "contamination_1",
         "cluster_units_mean", "small_cells_share"]
COLUMNS = _COMP[: _COMP.index("tau2_hat_mean") + 1] + EXTRA + _COMP[_COMP.index("pair"):]


# ----------------------------------------------------------------------------
# Clustering
# ----------------------------------------------------------------------------


class Cells(NamedTuple):
    """The cells of a replicate, pooled in the order of its units: ``counts`` (n_genes, n_cells), ``lib``,
    ``donor`` and the true ``state`` of each cell."""
    counts: np.ndarray
    lib: np.ndarray
    donor: np.ndarray
    state: np.ndarray


def pooled(dataset: G.Dataset) -> Cells:
    """All cells of a replicate dataset, side by side."""
    units = dataset.units
    n = [u.block.n_cells for u in units]
    return Cells(np.concatenate([u.block.counts for u in units], axis=1), np.concatenate([u.block.lib for u in units]),
                 np.repeat([u.donor for u in units], n), np.concatenate([u.true_state for u in units]).astype(np.int64))


def embed(counts: np.ndarray, lib: np.ndarray, genes=None, n_components: int = N_COMPONENTS) -> np.ndarray:
    """The principal-component scores of the cells, (n_cells, n_components): x = log1p(1e4 Y / lib) of the genes
    ``genes`` (all by default), each gene centred and divided by its SD over the cells, then the exact singular
    value decomposition of the cells x genes matrix; the scores are U S of the leading components, each with the
    sign that makes its largest loading positive.  A gene without variance stays at 0."""
    x = np.log1p(S.LOG_SCALE * (counts if genes is None else counts[genes]) / lib)
    x -= x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, ddof=1, keepdims=True)
    x /= np.where(sd > 0, sd, 1.0)
    u, s, vt = np.linalg.svd(x.T, full_matrices=False)
    sign = np.sign(vt[np.arange(len(s)), np.abs(vt).argmax(axis=1)])
    return u[:, :n_components] * (s * sign)[:n_components]


def kmeans(scores: np.ndarray, label: str, k: int = N_CLUSTERS, n_init: int = N_INIT) -> np.ndarray:
    """The cluster 0..k-1 of each cell: k-means of scikit-learn (k-means++ starts, Lloyd) with ``n_init`` starts,
    seeded by an integer drawn from the stream ``label`` and run on one thread, so that the clusters do not depend
    on the number of threads."""
    seed = int(common.rng(label).integers(0, 2 ** 32))
    with threadpool_limits(limits=1):
        fit = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(scores)
    return fit.labels_.astype(np.int64)


def match(cluster: np.ndarray, state: np.ndarray, k: int = N_CLUSTERS) -> tuple[np.ndarray, np.ndarray]:
    """``(code, overlap)``: ``overlap[c, s]`` counts the cells of cluster c with true state s, and ``code[c]`` is
    the true state that the Hungarian method matches to cluster c (the one-to-one matching with the largest total
    overlap)."""
    overlap = np.zeros((k, k), dtype=np.int64)
    np.add.at(overlap, (cluster, state), 1)
    rows, cols = linear_sum_assignment(overlap, maximize=True)
    code = np.empty(k, dtype=np.int64)
    code[rows] = cols
    return code, overlap


def misclassification(cluster_state: np.ndarray, state: np.ndarray) -> dict:
    """The misclassification of a replicate from the matched cluster and the true state of each cell: the share
    of cells whose cluster is not the one matched to their true state; the same among the cells of true state 1;
    and the share of the cells of the cluster matched to true state 1 that have another true state."""
    wrong = cluster_state != state
    first, matched = state == 0, cluster_state == 0
    return {"misclassification": float(wrong.mean()),
            "misclass_state1": float(wrong[first].mean()) if first.any() else math.nan,
            "contamination_1": float(wrong[matched].mean()) if matched.any() else math.nan}


# ----------------------------------------------------------------------------
# Units of the cluster analysis
# ----------------------------------------------------------------------------


class _Stream:
    """A cell whose sub-streams carry one more token: ``replicate.Units`` then draws the jackknife allocations of
    the cluster units from ``<data stream>.jk.cluster``."""

    def __init__(self, cell, token: str) -> None:
        self._cell, self._token = cell, token

    def stream(self, r: int, *tokens: str) -> str:
        return self._cell.stream(r, *tokens, self._token)


def cluster_dataset(cells: Cells, cluster_state: np.ndarray, n_states: int) -> tuple[G.Dataset, int, int]:
    """The units of the cluster analysis as a dataset of the pair: one unit per donor and cluster with at least 50
    cells (no cap), its cells in the order of the pooled cells.  Also returns the number of donor x cluster groups
    below 50 cells and the number of their cells."""
    key = cells.donor * n_states + cluster_state
    order = np.argsort(key, kind="stable")
    groups, start, size = np.unique(key[order], return_index=True, return_counts=True)
    units = []
    for g, s, n in zip(groups, start, size):
        if n >= MIN_CELLS:
            idx = order[s:s + n]
            units.append(G.Unit(donor=int(g // n_states), state=int(g % n_states),
                                block=S.Block(counts=cells.counts[:2, idx], lib=cells.lib[idx])))
    small = size < MIN_CELLS
    return G.Dataset(units=units, K=n_states, info={}), int(small.sum()), int(size[small].sum())


def edge_states(units: R.Units, values: np.ndarray, min_donors: int = MIN_DONORS) -> tuple[np.ndarray, np.ndarray]:
    """``(values, donors)``: the unit values with the units of a cluster that is no edge-state made ineligible, and
    the donors of each cluster with a unit that passes the block rules (50 cells, both genes detected).  A cluster
    is an edge-state with at least ``min_donors`` such donors."""
    donors = np.bincount(units.state[units.ok], minlength=units.K)
    out = values.copy()
    out[donors[units.state] < min_donors, U.ELIGIBLE] = 0.0
    return out, donors


def mean_z(values: np.ndarray, keep=None) -> float:
    """Mean scale-O z over the units with a value (of ``keep``, when given), NaN without any."""
    has = values[:, U.ELIGIBLE] > 0
    if keep is not None:
        has = has & keep
    return float(values[has, U.Z].mean()) if has.any() else math.nan


# ----------------------------------------------------------------------------
# A replicate
# ----------------------------------------------------------------------------


def analyse(cell, r: int, dataset: G.Dataset) -> list[dict]:
    """The record rows of one replicate: the dataset, the clustering, and M2-O with the cluster states and with the
    true states (module docstring)."""
    out = [R.dataset_record(dataset)]
    plan = {row.analysis: row for row in cell.rows_at(r) if row.method == METHOD}
    if not plan:
        return out
    cells, n_states = pooled(dataset), dataset.K
    genes = None if cell.value("arm") == "with" else np.arange(2, cells.counts.shape[0])
    found = kmeans(embed(cells.counts, cells.lib, genes), cell.stream(r, "kmeans"), n_states)
    code, _ = match(found, cells.state, n_states)
    cluster_state = code[found]                         # the cluster of each cell, named by its matched true state

    oracle = R.Units(cell, r, dataset)
    v_true = oracle.values(do_d=False, do_l=False)[SCALE]
    clustered, small_groups, small_cells = cluster_dataset(cells, cluster_state, n_states)
    units = R.Units(_Stream(cell, CLUSTER), r, clustered)
    v_all = units.values(do_d=False, do_l=False)[SCALE]
    v_cluster, donors = edge_states(units, v_all)
    out.append({"method": CLUSTERING, "unit": "", "scale": "", "analysis": "", "status": DECIDED,
                "n_cells": int(len(cells.lib)), "cluster_units": len(units), "small_groups": small_groups,
                "small_cells": small_cells, "z_cluster": mean_z(v_all), "z_true": mean_z(v_true),
                "z_cluster_1": mean_z(v_all, units.state == 0), "z_true_1": mean_z(v_true, oracle.state == 0)}
               | misclassification(cluster_state, cells.state))
    for analysis, row in plan.items():
        base = {"method": row.method, "scale": row.scale, "analysis": analysis}
        if analysis == ORACLE:
            sc = R.stage2_scale(v_true, oracle.donor, oracle.state, n_states, SCALE)
            out += R.m2_records(base, sc, len(oracle))
        else:
            sc = R.stage2_scale(v_cluster, units.donor, units.state, n_states, SCALE)
            rows = R.m2_records(base, sc, len(units))
            rows[0] |= {f"unit_donors_{k + 1}": int(d) for k, d in enumerate(donors)}
            out += rows
    return out


@dataclass(frozen=True, eq=False)
class Context:
    """What the replicates and the tables of S6 need: the ``calibration`` table, the ``params`` of each cell
    (cell id -> ``generator.Params``), its stored ``truths`` (cell id -> ``truth.Truth``; a cell without a stored
    truth has none) and the ``sizes`` of a truth run."""
    calibration: C.Calibration
    params: dict
    truths: dict = field(default_factory=dict)
    sizes: C.Sizes = C.SIZES

    def truth(self, cell) -> TR.Truth:
        """The truth of a cell: the stored one, otherwise computed (``truth.truth``)."""
        if cell.cell_id not in self.truths:
            self.truths[cell.cell_id] = TR.truth(cell, self.calibration, self.sizes)
        return self.truths[cell.cell_id]


def prepare(calibration: C.Calibration, root=None, j_star=None, sizes: C.Sizes = C.SIZES,
            truths: bool = False) -> Context:
    """The parameters of the S6 cells and the truths of their oracle states that the calibration table holds.
    ``truths=True`` computes the others now; otherwise :func:`tables` computes a truth when it needs it.  ``root``
    and ``j_star`` are not used: S6 writes nothing before its replicates and does not need J_min."""
    cells = D.cells(SCENARIO)
    stored = {c.cell_id: TR.from_rows(c, calibration) for c in cells}
    context = Context(calibration, {c.cell_id: C.params(c, calibration) for c in cells},
                      {k: v for k, v in stored.items() if v is not None}, sizes)
    if truths:
        for c in cells:
            context.truth(c)
    return context


def replicate(cell, r: int, context: Context) -> list[dict]:
    """Generate replicate ``r`` of an S6 cell and analyse it: the record rows of ``sagmb.sim.store``."""
    return analyse(cell, int(r), G.draw(cell, int(r), context.params[cell.cell_id]))


# ----------------------------------------------------------------------------
# Summary rows
# ----------------------------------------------------------------------------


def frame(rows: list[dict]) -> pd.DataFrame:
    """The table ``sim_cond_cluster`` of ``rows``, with its columns in their fixed order; counts are integers."""
    unknown = sorted({k for row in rows for k in row} - set(COLUMNS))
    if unknown:
        raise ValueError(f"{TABLE} has no columns {unknown}")
    out = pd.DataFrame(rows, columns=COLUMNS)
    for c in T.INTEGERS + ("n_dropped",):
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").round().astype("Int64")
    return out


def _num(frame_: pd.DataFrame, column: str) -> np.ndarray:
    """A column as floats, NaN where missing or where the records have no such column."""
    if column not in frame_.columns:
        return np.full(len(frame_), np.nan)
    return pd.to_numeric(frame_[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def oracle_kind(cell) -> str:
    """What the rejection rate of the oracle analysis is: a size where the states are identical (Delta_ab = 0), and
    an artefactual-conditionality rate where the pair is shifted in true state 1 (``sim.cond_metrics``)."""
    return T.SIZE if cell.value("Delta_ab") == 0 else T.ARTEFACT


def paired_row(a: pd.Series, b: pd.Series) -> dict:
    """The columns of a paired difference a - b within replicates: the difference, the replicate-clustered interval
    mean +- 1.96 SD / sqrt(R) over the replicates with both values, and the three-way label against 0."""
    p = summary.paired_difference(a, b)
    return {"R": int(max(len(a), len(b))), "n": p.n, "n_dropped": p.n_dropped, "rate": p.difference, "lo": p.lower,
            "hi": p.upper, "label_kind": T.THREE_WAY, "label": p.label}


def summarise(cell, records: pd.DataFrame, calibration: dict | None = None, truth=None) -> list[dict]:
    """The rows of an S6 cell in ``sim_cond_cluster`` from its replicate records.

    Per analysis (cluster, oracle): the contrast t of state 1 (rate, counts, Clopper-Pearson limits and the columns
    of a contrast test), TREAT and the omnibus.  The oracle rows carry the true scale-O delta of state 1 and the
    label of their kind; the cluster rows carry neither.  Then the paired difference 'cluster minus oracle' of the
    two rejection indicators of the contrast t; the misclassification rate (column ``rate``: the mean over the
    replicates, with its replicate-bootstrap percentile interval); and the within-state correlation, for state 1
    and for all states: the mean scale-O z over the cluster units (``z_cluster``, as a correlation ``r_cluster``)
    and over the true-state units (``z_true``, ``r_true``), with their paired difference in ``rate``.

    ``calibration``: the plain calibration values of the cell that the table prints; ``truth``: the truth of the
    oracle states (``truth.Truth``, or the mapping of ``tables.truth_values``).
    """
    rec = records.copy()
    for c in ("scale", "analysis", "unit"):
        rec[c] = rec[c].astype(object).where(rec[c].notna(), "") if c in rec.columns else ""
    ident = {"scenario": cell.scenario, "cell_id": cell.cell_id, "scale": SCALE, "role": ""}
    out, decision = [], {}
    for analysis in (CLUSTER, ORACLE):
        row = cell.row(METHOD, SCALE, analysis)
        m2 = rec[(rec["method"] == METHOD) & (rec["analysis"] == analysis) & (rec["replicate"] < row.n)]
        m2 = m2.sort_values("replicate", kind="stable")
        stored, omnibus = m2[m2["unit"] == R.state_unit(0)], m2[m2["unit"] == R.OMNIBUS]
        kind = oracle_kind(cell) if analysis == ORACLE else T.POWER
        mu = delta = se = math.nan
        if analysis == ORACLE:
            mu, delta, se = T.truth_values(truth, SCALE, "", 0)
            if kind == T.SIZE and not math.isfinite(delta):
                delta, se = 0.0, 0.0
        true = {"true_delta": delta, "true_delta_se": se}
        head = ident | {"analysis": analysis, "class": row.cls}
        counted = (stored["status"] == DECIDED).to_numpy()
        tau2 = _num(m2[m2["unit"] == R.UNITS], "tau2")
        tau2 = tau2[np.isfinite(tau2)]
        out.append(head | {"method": f"{METHOD} contrast t", "unit": R.state_unit(0)}
                   | T.rate_row(stored, row.cls, kind) | true | T.contrast_columns(stored, counted, delta, mu)
                   | {"true_mu": mu, "tau2_hat_mean": float(tau2.mean()) if tau2.size else math.nan})
        p_treat = _num(stored, "p_treat")
        treat = stored.assign(_treat=np.where(np.isfinite(p_treat), (p_treat < ALPHA).astype(float), np.nan))
        out.append(head | {"method": f"{METHOD} TREAT", "unit": R.state_unit(0)}
                   | T.rate_row(treat, row.cls, kind, "excluded", "_treat") | true)
        out.append(head | {"method": f"{METHOD} omnibus", "unit": R.OMNIBUS} | T.rate_row(omnibus, row.cls, kind)
                   | {"true_delta": math.nan, "true_delta_se": math.nan})
        decision[analysis] = pd.Series(np.where(counted, _num(stored, "decision"), np.nan),
                                       index=stored["replicate"].to_numpy())
    cls = cell.row(METHOD, SCALE, CLUSTER).cls
    blank = ident | {"analysis": "", "class": cls}
    out.append(blank | {"method": PAIRED, "unit": ""} | paired_row(decision[CLUSTER], decision[ORACLE]))

    n_rep = cell.row(METHOD, SCALE, CLUSTER).n
    cl = rec[(rec["method"] == CLUSTERING) & (rec["replicate"] < n_rep)].sort_values("replicate", kind="stable")
    index = cl["replicate"].to_numpy()
    wrong = _num(cl, "misclassification")
    wrong = wrong[np.isfinite(wrong)]
    new = blank | {"method": MISCLASSIFICATION, "unit": "cells", "R": int(len(cl)), "n": int(len(wrong)),
                   "label_kind": "", "label": ""}
    if len(wrong):
        lo, hi = summary.bootstrap_interval(wrong, np.mean, cell.mcboot(MISCLASSIFICATION))
        cells_total = np.nansum(_num(cl, "n_cells"))
        new |= {"rate": float(wrong.mean()), "lo": lo, "hi": hi,
                "misclass_state1": float(np.nanmean(_num(cl, "misclass_state1"))),
                "contamination_1": float(np.nanmean(_num(cl, "contamination_1"))),
                "cluster_units_mean": float(np.nanmean(_num(cl, "cluster_units"))),
                "small_cells_share": float(np.nansum(_num(cl, "small_cells")) / cells_total) if cells_total else
                math.nan}
    out.append(new)
    for unit, tag in ((R.state_unit(0), "_1"), ("all states", "")):
        a, b = _num(cl, f"z_cluster{tag}"), _num(cl, f"z_true{tag}")
        both = np.isfinite(a) & np.isfinite(b)
        new = blank | {"method": WITHIN, "unit": unit} | paired_row(pd.Series(a, index=index),
                                                                    pd.Series(b, index=index))
        if both.any():
            new |= {"z_cluster": float(a[both].mean()), "z_true": float(b[both].mean()),
                    "r_cluster": math.tanh(float(a[both].mean())), "r_true": math.tanh(float(b[both].mean()))}
        out.append(new)

    shared = {k: v for k, v in (calibration or {}).items() if k in T.CALIBRATION and k in COLUMNS}
    data = rec[rec["method"] == R.DATASET]
    for c in ("redraws", "absent"):
        v = _num(data, c)
        if np.isfinite(v).any():
            shared[c] = int(np.nansum(v))
    return [x | {k: v for k, v in shared.items() if k not in x} for x in out]


def tables(cells, root, context: Context) -> dict[str, pd.DataFrame]:
    """The table ``sim_cond_cluster`` of the S6 cells and an empty table of switch inputs (no rule reads S6).

    ``root``: the folder of the C1 simulation outputs, a folder named ``cond``; the records of a cell are those of
    ``Store(root.parent, cell.stem)``.  A cell whose replicates are not all stored is left out and named in
    ``attrs['left_out']`` of the returned table.  The truth of a cell that the calibration table does not hold is
    computed."""
    rows, left_out = [], []
    for cell in cells:
        if cell.scenario != SCENARIO:
            continue
        records = Store(Path(root).parent, cell.stem)
        n = sum(1 for r in records.done() if r < cell.R)
        if n < cell.R:
            left_out.append((cell.stem, n, cell.R, "replicates not complete"))
            continue
        truth = context.truth(cell)
        rows += summarise(cell, records.read(), T.calibration_values(cell, context.calibration, truth), truth)
    out = frame(rows)
    out.attrs["left_out"] = left_out
    return {TABLE: out, "switch_inputs": T.frame(T.SWITCH, [])}
