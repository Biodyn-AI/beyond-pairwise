"""Design values that the C1 simulator takes from the real design: one-gene and design quantities only.

Every value is computed from a stored output of an earlier stage by the rule that its key states: the committed
design tables, the marginals outputs (block index, per-state gene detection and reliability, the in-cap block sums
of the log library and of the detection counts), the per-cell design columns of the extract and the edge sets of
``sagmb.data.design_sets``.  Nothing here reads a count matrix or computes a statistic of two genes; an edge-state's
blocks are products of one-gene block indicators.

Keys followed, with the function of each:

* ``sim.cond_generator`` (:func:`generator_inputs`): S, the median over the immune analysis states of the state
  median lib_decontx_nondom; sd_lib, the median over these states of the pooled within-block SD of the log library;
  sd_eta, the median over these states of the SD across donors of the donor-mean log library; the detection and
  reliability targets d_TF, d_target, R_TF, R_target, medians over the immune E1 edge-states at J_min = 5 of the
  TF's and of the target's per-state detection and R_hat, rounded to 0.01; the detection pairs median, low (20th
  percentiles) and high (75th percentiles);
* ``sim.cond_s1`` (:func:`s1_inputs`): the largest and smallest state median library (factor ii) and the largest and
  smallest state pooled within-block SD of the log library (factor iii);
* ``sim.cond_compositional`` (:func:`compositional_inputs`): the q25 and q75 of the non-library fraction of plasma
  cell and of B cell, and the Beta law with those two quantiles;
* ``sim.cond_run`` (:func:`run_shares`): the largest-run shares of in-cap cells of the 10x 3' label blocks of the
  immune analysis states with in-cap cells in at least 2 runs;
* ``sim.cond_s4b`` (:func:`s4b_incidence`): the incidence of E1 at a given J, as arrays: every edge, its eligible
  edge-states, donors, units and passing label blocks with their in-cap and QC cell counts, the weights of
  ``cond.unit_statistic`` and each gene's in-cap detection in the block;
* ``sim.cond_s5`` (:func:`s5_design`): the 200 profile edges drawn from E1 at a given J and the design of each
  profile (eligible edge-states, donors, tissues, passing label blocks, in-cap cells with their 10X runs and
  libraries, per-state detection and R_hat of its two genes), and the same for the lung-like arm from the lung
  pairs of ``cond.lung``;
* ``sim.design_inputs`` and ``sim.cond_sequencing``: which files a C1 simulation may read.

:func:`calibration_rows` gives the scalar values as rows (quantity, value, source, derivation) for the calibration
table of the simulation.

Readings, where the texts are silent: 'the immune E1 edge-states at J_min = 5' are the eligible edge-states of the
pairs in E1 at J_min = 5; a median of an even count is the mean of the two middle values, a percentile is linear
between order statistics, and rounding to 0.01 is half up; the pooled within-block SD divides by cells minus blocks;
a donor's mean log library weights its blocks by their cells, and the SD across donors divides by donors minus 1;
the Beta law is fitted to the unrounded quantiles of the design table; the pairs of a set are drawn in the order of
the membership list; the lung profiles are drawn on their own stream.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, special

from sagmb import common
from sagmb.data import design_sets as ds
from sagmb.data import marginals as mg
from sagmb.data import states as st
from sagmb.sim import intervals, labels

PRIMARY = ds.PRIMARY
LUNG = ds.LUNG
J_REFERENCE = 5                       # the detection and reliability targets are taken on E1 at J_min = 5
N_PROFILES = 200                      # profile edges of an S5 arm
COMPOSITIONAL_STATES = ("plasma cell", "B cell")       # state 1 and states 2-4 of the compositional arm
RUNS_MIN = 2                          # a block enters the run distribution with in-cap cells in >= 2 runs
ROUND = "0.01"
ROW_COLUMNS = ["quantity", "value", "source", "derivation"]
T_LIBRARIES = "{TABLES}/design_libraries.csv"
T_RUNS = "{TABLES}/design_runs.csv"
F_SUMS = "{OUT}/marginals/immune/block_sums.h5 (in-cap group) with blocks.parquet"
F_STATE_GENES = "{OUT}/marginals/immune/state_genes.parquet on {OUT}/design_sets/immune/edge_states.parquet"


@dataclass(frozen=True)
class Sources:
    """Where the inputs are: the committed design tables, the marginals outputs, the per-cell design copies and
    the design_sets outputs."""
    tables: Path
    marginals: Path
    pinned: Path
    sets: Path


def sources(tables: Path | None = None, marginals: Path | None = None, pinned: Path | None = None,
            sets: Path | None = None) -> Sources:
    """The default locations (``common.TABLES``, ``common.OUT``), each replaceable."""
    return Sources(tables=Path(tables) if tables is not None else common.TABLES,
                   marginals=Path(marginals) if marginals is not None else common.OUT / "marginals",
                   pinned=Path(pinned) if pinned is not None else common.OUT / "pinned",
                   sets=Path(sets) if sets is not None else common.OUT / "design_sets")


def _row(quantity: str, value, source: str, derivation: str) -> dict:
    return {"quantity": quantity, "value": float(value), "source": source, "derivation": derivation}


def round_half_up(x: float) -> float:
    """``x`` rounded to 0.01, ties away from zero, from its shortest decimal (``intervals.round_half_up``)."""
    return float(intervals.round_half_up(float(x), ROUND))


# ----------------------------------------------------------------------------
# Libraries: depth and spread (sim.cond_generator, sim.cond_s1)
# ----------------------------------------------------------------------------


def state_libraries(src: Sources | None = None) -> pd.DataFrame:
    """The rows of design_libraries.csv of the immune analysis states (10x 3', regime-eligible), by state."""
    src = src or sources()
    t = pd.read_csv(src.tables / "design_libraries.csv")
    t = t[(t["dataset"] == PRIMARY) & (t["stratum"] == st.ELIGIBILITY_STRATUM) & t["regime_eligible"].astype(bool)]
    return t.set_index("state").sort_index()


def library_spread(blocks: pd.DataFrame, n_cells, sum_loglib, sumsq_loglib) -> pd.DataFrame:
    """Per state, the spread of l = log lib_decontx_nondom over the in-cap cells of its label blocks.

    ``blocks`` holds the label blocks (``row``, ``state``, ``donor_id``); the three arrays are the block sums
    indexed by ``row``.  ``sd_within``: the pooled within-block SD, sqrt(sum_b (sumsq_b - sum_b^2 / n_b) / (N - B)).
    ``sd_donor``: the SD (divisor donors - 1) across donors of the donor-mean l, a donor's mean being
    sum of l over its cells of the state / those cells.
    """
    n = np.asarray(n_cells, dtype=float)
    s, q = np.asarray(sum_loglib, dtype=float), np.asarray(sumsq_loglib, dtype=float)
    rows = []
    for state, bs in blocks.groupby("state", sort=True):
        r = bs["row"].to_numpy()
        nb, sb = n[r], s[r]
        ssw = float(np.clip(q[r] - sb ** 2 / nb, 0.0, None).sum())
        d = pd.DataFrame({"donor": bs["donor_id"].astype(str).to_numpy(), "n": nb, "s": sb}).groupby("donor").sum()
        rows.append({"state": state, "n_blocks": int(len(r)), "n_donors": int(len(d)), "n_cells": int(nb.sum()),
                     "sd_within": float(np.sqrt(ssw / (nb.sum() - len(r)))),
                     "sd_donor": float((d["s"] / d["n"]).std(ddof=1))})
    return pd.DataFrame(rows).set_index("state")


def state_library_spread(src: Sources | None = None, dataset: str = PRIMARY) -> pd.DataFrame:
    """:func:`library_spread` of the eligible 10x 3' label blocks of the analysis states of ``dataset``, from the
    in-cap block sums n_cells, sum_loglib and sumsq_loglib of the marginals stage."""
    src = src or sources()
    po = mg.paths(dataset, src.marginals)
    blocks, _ = ds.analysis_blocks(pd.read_parquet(po["blocks"]), dataset)
    a = mg.read_block_sums(po["sums"], names=mg.BLOCK_VECTORS)
    return library_spread(blocks, a["n_cells"], a["sum_loglib"], a["sumsq_loglib"])


# ----------------------------------------------------------------------------
# Detection and reliability targets (sim.cond_generator)
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Targets:
    """The gene targets of ``sim.cond_generator``, rounded to 0.01: detection and reliability of the TF and of the
    target, and the three detection pairs (TF, target); ``unrounded`` holds the values before rounding."""
    d_tf: float
    d_target: float
    r_tf: float
    r_target: float
    pairs: dict
    unrounded: dict
    n_edge_states: int


def detection_targets(det_tf, det_target, r_tf, r_target) -> Targets:
    """Medians of the four arrays (one value per edge-state), and the 20th and 75th percentiles of the two
    detections (linear interpolation between order statistics), each rounded half up to 0.01."""
    x = {"d_tf": np.asarray(det_tf, float), "d_target": np.asarray(det_target, float),
         "r_tf": np.asarray(r_tf, float), "r_target": np.asarray(r_target, float)}
    if len({len(v) for v in x.values()}) != 1 or not len(x["d_tf"]) or any(np.isnan(v).any() for v in x.values()):
        raise ValueError("the four arrays need one finite value per edge-state")
    raw = {k: float(np.median(v)) for k, v in x.items()}
    for name, p in (("low", 0.20), ("high", 0.75)):
        raw[f"{name}_tf"] = float(np.quantile(x["d_tf"], p))
        raw[f"{name}_target"] = float(np.quantile(x["d_target"], p))
    r = {k: round_half_up(v) for k, v in raw.items()}
    pairs = {"median": (r["d_tf"], r["d_target"]), "low": (r["low_tf"], r["low_target"]),
             "high": (r["high_tf"], r["high_target"])}
    return Targets(d_tf=r["d_tf"], d_target=r["d_target"], r_tf=r["r_tf"], r_target=r["r_target"], pairs=pairs,
                   unrounded=raw, n_edge_states=int(len(x["d_tf"])))


def state_gene_arrays(dataset: str, states, src: Sources | None = None,
                      columns=("detection", "R_hat", "mean_x")) -> dict:
    """{column: (states x genes) array} of the 10x 3' rows of the marginals state_genes table (one-gene moments
    pooled over the eligible blocks of the state, in-cap cells); genes in column order, NaN where there is no row."""
    src = src or sources()
    po = mg.paths(dataset, src.marginals)
    n_genes = len(pd.read_parquet(po["genes"], columns=["col"]))
    sg = pd.read_parquet(po["state_genes"], columns=["stratum", "state", "col", *columns])
    sg = sg[sg["stratum"] == st.ELIGIBILITY_STRATUM]
    out = {c: np.full((len(states), n_genes), np.nan) for c in columns}
    for k, state in enumerate(states):
        g = sg[sg["state"] == state]
        for c in columns:
            out[c][k, g["col"].to_numpy()] = g[c].to_numpy(float)
    return out


def gene_columns(dataset: str, ensembl_ids, src: Sources | None = None) -> np.ndarray:
    """The gene column (marginals gene index) of each Ensembl id."""
    src = src or sources()
    g = pd.read_parquet(mg.paths(dataset, src.marginals)["genes"], columns=["col", "ensembl_id"])
    col = pd.Series(g["col"].to_numpy(), index=g["ensembl_id"].astype(str)).reindex(pd.Index(ensembl_ids))
    if col.isna().any():
        raise ValueError(f"{dataset}: {int(col.isna().sum())} genes of the edge sets are not in the gene index")
    return col.to_numpy(np.int64)


def edge_state_marginals(dataset: str, j: int, src: Sources | None = None,
                         sets: ds.EdgeSets | None = None) -> pd.DataFrame:
    """One row per eligible edge-state at donor threshold j of the pairs in the set at j (E1, or the lung pairs):
    edge, state, n_donors and the state_genes detection, R_hat and mean_x of its TF and of its target."""
    src = src or sources()
    sets = sets if sets is not None else ds.read_sets(dataset, src.sets)
    keep = np.flatnonzero(sets.eligible(j) & sets.members(j)[sets.es_edge])
    edge, k = sets.es_edge[keep], sets.es_state[keep]
    a = gene_columns(dataset, sets.tf, src)[edge]
    b = gene_columns(dataset, sets.target, src)[edge]
    sg = state_gene_arrays(dataset, sets.states, src)
    out = pd.DataFrame({"edge": edge, "state": np.array(sets.states, dtype=object)[k],
                        "n_donors": sets.es_donors[keep]})
    for name, col in (("det", "detection"), ("r", "R_hat"), ("mean_x", "mean_x")):
        out[f"{name}_tf"] = sg[col][k, a]
        out[f"{name}_target"] = sg[col][k, b]
    return out


@dataclass(frozen=True)
class GeneratorInputs:
    """The design values of ``sim.cond_generator``: depth S, the library spreads sd_lib and sd_eta, and the gene
    targets; ``states`` holds the per-state values that the medians are taken over."""
    S: float
    sd_lib: float
    sd_eta: float
    targets: Targets
    states: pd.DataFrame

    def rows(self) -> list[dict]:
        t, n = self.targets, len(self.states)
        over = f"over the {t.n_edge_states} eligible edge-states of the pairs in E1 at J_min = {J_REFERENCE}"
        out = [
            _row("S", self.S, T_LIBRARIES,
                 f"median over the {n} immune analysis states of the state median lib_decontx_nondom"),
            _row("sd_lib", self.sd_lib, F_SUMS, f"median over the {n} states of the pooled within-block SD of "
                                                "log lib_decontx_nondom (divisor cells - blocks)"),
            _row("sd_eta", self.sd_eta, F_SUMS, f"median over the {n} states of the SD across donors (divisor "
                                                "donors - 1) of the donor-mean log lib_decontx_nondom"),
        ]
        for q, v, what in (("d_TF", t.d_tf, "the TF's state detection"),
                           ("d_target", t.d_target, "the target's state detection"),
                           ("R_TF", t.r_tf, "the TF's state R_hat"), ("R_target", t.r_target, "the target's R_hat")):
            out.append(_row(q, v, F_STATE_GENES, f"median of {what} {over}, rounded half up to 0.01"))
        for name, what in (("median", "medians"), ("low", "20th percentiles"), ("high", "75th percentiles")):
            for gene, v in zip(("TF", "target"), t.pairs[name]):
                out.append(_row(f"pair.{name}.{gene}", v, F_STATE_GENES,
                                f"detection pair '{name}': the {what} of the {gene}'s state detection {over} "
                                "(linear interpolation), rounded half up to 0.01"))
        return out


def generator_inputs(src: Sources | None = None) -> GeneratorInputs:
    src = src or sources()
    lib = state_libraries(src)
    spread = state_library_spread(src)
    if set(lib.index) != set(spread.index):
        raise ValueError("design_libraries.csv and the marginals block index name different analysis states")
    states = spread.join(lib[["lib_decontx_nondom_median"]])
    m = edge_state_marginals(PRIMARY, J_REFERENCE, src)
    return GeneratorInputs(S=float(np.median(states["lib_decontx_nondom_median"])),
                           sd_lib=float(np.median(states["sd_within"])), sd_eta=float(np.median(states["sd_donor"])),
                           targets=detection_targets(m["det_tf"], m["det_target"], m["r_tf"], m["r_target"]),
                           states=states)


# ----------------------------------------------------------------------------
# S1 factors (ii) and (iii), compositional arm, run arm
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class S1Inputs:
    """``sim.cond_s1``: state 1 takes the largest and states 2-4 the smallest value among the immune analysis
    states, of the state median library (factor ii) and of the state pooled within-block SD of the log library
    (factor iii); each with the state it comes from."""
    depth_largest: float
    depth_largest_state: str
    depth_smallest: float
    depth_smallest_state: str
    sd_lib_largest: float
    sd_lib_largest_state: str
    sd_lib_smallest: float
    sd_lib_smallest_state: str

    def rows(self) -> list[dict]:
        d = "state median lib_decontx_nondom among the immune analysis states"
        s = "state pooled within-block SD of log lib_decontx_nondom among the immune analysis states"
        return [_row("s1.depth.largest", self.depth_largest, T_LIBRARIES, f"largest {d}: {self.depth_largest_state}"),
                _row("s1.depth.smallest", self.depth_smallest, T_LIBRARIES,
                     f"smallest {d}: {self.depth_smallest_state}"),
                _row("s1.sd_lib.largest", self.sd_lib_largest, F_SUMS, f"largest {s}: {self.sd_lib_largest_state}"),
                _row("s1.sd_lib.smallest", self.sd_lib_smallest, F_SUMS,
                     f"smallest {s}: {self.sd_lib_smallest_state}")]


def s1_inputs(src: Sources | None = None) -> S1Inputs:
    src = src or sources()
    depth = state_libraries(src)["lib_decontx_nondom_median"]
    sd = state_library_spread(src)["sd_within"]
    return S1Inputs(float(depth.max()), str(depth.idxmax()), float(depth.min()), str(depth.idxmin()),
                    float(sd.max()), str(sd.idxmax()), float(sd.min()), str(sd.idxmin()))


def beta_from_quantiles(q25: float, q75: float, probs: tuple[float, float] = (0.25, 0.75)) -> tuple[float, float]:
    """(a, b) of the Beta law whose quantiles at ``probs`` are ``q25`` and ``q75`` (quantile matching).

    Solved in (log a, log b) from the moment start mean = (q25 + q75) / 2, SD = (q75 - q25) / 1.349; the two
    quantiles of the result equal the targets to 1e-10.
    """
    if not 0.0 < q25 < q75 < 1.0:
        raise ValueError("the quantiles need 0 < q25 < q75 < 1")
    mean, sd = (q25 + q75) / 2.0, (q75 - q25) / 1.349
    nu = max(mean * (1.0 - mean) / sd ** 2 - 1.0, 0.5)

    def gap(t):
        a, b = np.exp(t)
        return special.betaincinv(a, b, np.asarray(probs)) - np.array([q25, q75])

    sol = optimize.root(gap, np.log([mean * nu, (1.0 - mean) * nu]), tol=1e-13)
    if not sol.success or np.abs(gap(sol.x)).max() > 1e-10:
        raise RuntimeError(f"no Beta law with quantiles {q25}, {q75}: {sol.message}")
    a, b = np.exp(sol.x)
    return float(a), float(b)


@dataclass(frozen=True)
class CompositionalInputs:
    """``sim.cond_compositional``: per state (plasma cell for state 1, B cell for states 2-4) the q25 and q75 of
    the non-library fraction 1 - lib_decontx_nondom / lib_decontx_all and the Beta (a, b) with those quantiles."""
    quantiles: dict
    beta: dict

    def rows(self) -> list[dict]:
        out = []
        for state in self.quantiles:
            tag = state.replace(" ", "_")
            for name, v in zip(("q25", "q75"), self.quantiles[state]):
                out.append(_row(f"comp.{tag}.{name}", v, T_LIBRARIES,
                                f"nonlibrary_fraction_{name} of the immune 10x 3' row of {state}"))
            for name, v in zip(("beta_a", "beta_b"), self.beta[state]):
                out.append(_row(f"comp.{tag}.{name}", v, T_LIBRARIES,
                                f"Beta law of {state} whose 0.25 and 0.75 quantiles equal its q25 and q75"))
        return out


def compositional_inputs(src: Sources | None = None) -> CompositionalInputs:
    lib = state_libraries(src)
    q = {s: (float(lib.at[s, "nonlibrary_fraction_q25"]), float(lib.at[s, "nonlibrary_fraction_q75"]))
         for s in COMPOSITIONAL_STATES}
    return CompositionalInputs(quantiles=q, beta={s: beta_from_quantiles(*q[s]) for s in q})


def largest_run_shares(runs: pd.DataFrame, states, dataset: str = PRIMARY, runs_min: int = RUNS_MIN) -> np.ndarray:
    """The largest-run share of in-cap cells of every 10x 3' label block of ``states`` with in-cap cells in at
    least ``runs_min`` 10X runs: the largest n_in_cap of the block's runs over their sum; sorted."""
    r = runs[(runs["dataset"] == dataset) & (runs["stratum"] == st.ELIGIBILITY_STRATUM)
             & runs["state"].isin(set(states))]
    g = r.groupby("block_id")["n_in_cap"]
    ok = g.apply(lambda x: int((x > 0).sum())) >= runs_min
    return np.sort((g.max() / g.sum())[ok].to_numpy(float))


@dataclass(frozen=True)
class RunShares:
    """``sim.cond_run``: the empirical distribution (sorted values) of the largest-run share."""
    shares: np.ndarray

    @property
    def quartiles(self) -> tuple[float, float, float]:
        return tuple(float(q) for q in np.quantile(self.shares, [0.25, 0.5, 0.75]))

    def rows(self) -> list[dict]:
        d = ("largest-run share of in-cap cells over the 10x 3' label blocks of the immune analysis states with "
             f"in-cap cells in >= {RUNS_MIN} runs")
        out = [_row("run.blocks", len(self.shares), T_RUNS, f"blocks of the {d}")]
        for name, v in zip(("q25", "q50", "q75"), self.quartiles):
            out.append(_row(f"run.share.{name}", v, T_RUNS, f"{name} (linear interpolation) of the {d}"))
        return out


def run_shares(src: Sources | None = None) -> RunShares:
    src = src or sources()
    runs = pd.read_csv(src.tables / "design_runs.csv")
    return RunShares(largest_run_shares(runs, state_libraries(src).index))


def calibration_rows(src: Sources | None = None) -> pd.DataFrame:
    """The scalar design values of the generator, S1, the compositional arm and the run arm as rows (quantity,
    value, source, derivation) of the calibration table."""
    src = src or sources()
    rows = (generator_inputs(src).rows() + s1_inputs(src).rows() + compositional_inputs(src).rows()
            + run_shares(src).rows())
    return pd.DataFrame(rows, columns=ROW_COLUMNS)


# ----------------------------------------------------------------------------
# Blocks and cells of a dataset's design (sim.cond_s4b, sim.cond_s5)
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class BlockDesign:
    """The eligible 10x 3' label blocks of the analysis states of a dataset, as arrays over blocks.

    ``block`` is the row of the marginals block index (the block id of the stored edge-states) and ``position``
    maps it back to the index here (-1 elsewhere).  ``donor``, ``tissue``, ``state``, ``unit`` (donor, tissue,
    state) and ``donor_state`` are codes; ``donors``, ``tissues`` and ``states`` name the first three.
    """
    dataset: str
    block: np.ndarray
    block_id: np.ndarray
    donor: np.ndarray
    tissue: np.ndarray
    state: np.ndarray
    unit: np.ndarray
    donor_state: np.ndarray
    n_in_cap: np.ndarray
    n_qc: np.ndarray
    donors: tuple[str, ...]
    tissues: tuple[str, ...]
    states: tuple[str, ...]
    position: np.ndarray

    @property
    def n_units(self) -> int:
        return int(self.unit.max()) + 1 if len(self.unit) else 0

    @property
    def n_donor_states(self) -> int:
        return int(self.donor_state.max()) + 1 if len(self.donor_state) else 0


def block_design(sets: ds.EdgeSets) -> BlockDesign:
    b = sets.blocks.sort_values("block", kind="mergesort").reset_index(drop=True)
    donor, donors = pd.factorize(b["donor_id"].astype(str), sort=True)
    tissue, tissues = pd.factorize(b["tissue_in_publication"].astype(str), sort=True)
    state = b["state"].map({s: k for k, s in enumerate(sets.states)}).to_numpy(np.int64)
    unit = pd.factorize(pd.MultiIndex.from_arrays([state, donor, tissue]), sort=True)[0]
    donor_state = pd.factorize(pd.MultiIndex.from_arrays([state, donor]), sort=True)[0]
    block = b["block"].to_numpy(np.int64)
    position = np.full(int(block.max()) + 1 if len(block) else 0, -1, dtype=np.int64)
    position[block] = np.arange(len(block))
    return BlockDesign(dataset=sets.dataset, block=block, block_id=b["block_id"].to_numpy(object),
                       donor=donor.astype(np.int32), tissue=tissue.astype(np.int32), state=state.astype(np.int32),
                       unit=unit.astype(np.int32), donor_state=donor_state.astype(np.int32),
                       n_in_cap=b["n_in_cap"].to_numpy(np.int64), n_qc=b["n_qc"].to_numpy(np.int64),
                       donors=tuple(donors), tissues=tuple(tissues), states=tuple(sets.states), position=position)


@dataclass(frozen=True)
class CellDesign:
    """The in-cap cells of the blocks of a ``BlockDesign``, block-major and in cap_rank order: the cells of block
    position p are ``cell_ptr[p]:cell_ptr[p + 1]``; ``run`` is a code into ``runs`` (10X run ids)."""
    cell_ptr: np.ndarray
    lib_decontx: np.ndarray
    lib_raw: np.ndarray
    run: np.ndarray
    runs: tuple[str, ...]


def cell_design(blocks: BlockDesign, src: Sources | None = None) -> CellDesign:
    """The per-cell design columns (lib_decontx_nondom, lib_raw_nondom, 10X_run) of the in-cap cells of every
    block, from the per-cell copy of the extract cell table."""
    src = src or sources()
    c = pd.read_parquet(src.pinned / blocks.dataset / "cells_design.parquet",
                        columns=["block_id", "10X_run", "in_cap", "cap_rank", "lib_decontx_nondom", "lib_raw_nondom"])
    pos = pd.Series(np.arange(len(blocks.block_id)), index=blocks.block_id)
    c = c[c["in_cap"].astype(bool) & c["block_id"].isin(pos.index)].copy()
    c["pos"] = c["block_id"].map(pos).to_numpy(np.int64)
    c = c.sort_values(["pos", "cap_rank"], kind="mergesort")
    n = np.bincount(c["pos"].to_numpy(), minlength=len(blocks.block_id))
    if not np.array_equal(n, blocks.n_in_cap):
        raise ValueError(f"{blocks.dataset}: the per-cell table and the block index disagree on the in-cap cells")
    run, runs = pd.factorize(c["10X_run"].astype(str), sort=True)
    return CellDesign(cell_ptr=np.concatenate([[0], np.cumsum(n)]).astype(np.int64),
                      lib_decontx=c["lib_decontx_nondom"].to_numpy(np.int64),
                      lib_raw=c["lib_raw_nondom"].to_numpy(np.int64), run=run.astype(np.int32), runs=tuple(runs))


def _subset_rows(ptr: np.ndarray, values: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The compressed rows ``rows`` of (ptr, values): (lengths, concatenated values)."""
    lens = np.diff(ptr)[rows]
    start = np.concatenate([[0], np.cumsum(lens)])[:-1]
    return lens, values[np.repeat(ptr[:-1][rows] - start, lens) + np.arange(int(lens.sum()))]


def _ptr(counts) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)


# ----------------------------------------------------------------------------
# S4b: the incidence of E1 at J (sim.cond_s4b)
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Incidence:
    """E1 at J_min = j with its eligible edge-states, units and passing label blocks, in nested compressed rows.

    Edges (``n_edges``, the order of the membership list): ``tf`` and ``target`` (Ensembl ids), ``edge_tf`` and
    ``edge_target`` (codes 0..n_tf - 1 and 0..n_target - 1 of the TF and of the target, for effects shared by the
    edges of a TF or of a target).  Edge-states of edge e: ``es_ptr[e]:es_ptr[e + 1]``, with ``es_state`` (code
    into ``blocks.states``) and ``es_donors`` (donors with a passing block).  Unit rows of edge-state i:
    ``row_ptr[i]:row_ptr[i + 1]``, one per unit (donor, tissue, state) with a passing block, with the codes
    ``row_unit``, ``row_donor`` and ``row_donor_state`` (global over edges) and ``row_v0`` = sum_l w_l^2 / (n_l - 3).
    Label blocks of unit row r: ``blk_ptr[r]:blk_ptr[r + 1]``, with ``blk_block`` (position in ``blocks``),
    ``blk_n`` (in-cap cells), ``blk_n_qc`` (QC cells), ``blk_w`` (n_qc over the sum of n_qc of the row's blocks,
    ``cond.unit_statistic``) and ``blk_d_tf``, ``blk_d_target`` (in-cap detection of each gene in the block,
    n_nonzero / n_cells).
    """
    j: int
    blocks: BlockDesign
    edge: np.ndarray
    tf: np.ndarray
    target: np.ndarray
    edge_tf: np.ndarray
    edge_target: np.ndarray
    n_tf: int
    n_target: int
    es_ptr: np.ndarray
    es_state: np.ndarray
    es_donors: np.ndarray
    row_ptr: np.ndarray
    row_unit: np.ndarray
    row_donor: np.ndarray
    row_donor_state: np.ndarray
    row_v0: np.ndarray
    blk_ptr: np.ndarray
    blk_block: np.ndarray
    blk_n: np.ndarray
    blk_n_qc: np.ndarray
    blk_w: np.ndarray
    blk_d_tf: np.ndarray
    blk_d_target: np.ndarray

    @property
    def n_edges(self) -> int:
        return len(self.edge)


def s4b_incidence(j: int, src: Sources | None = None, dataset: str = PRIMARY) -> Incidence:
    """The incidence of E1 at J_min = ``j`` (for ``dataset`` lung: of the lung pairs), from the design_sets
    outputs and the in-cap detection counts n_nonzero and n_cells of the marginals block sums."""
    src = src or sources()
    sets = ds.read_sets(dataset, src.sets)
    bd = block_design(sets)
    member = sets.members(j)
    edge = np.flatnonzero(member)
    new_edge = np.cumsum(member) - 1
    es = np.flatnonzero(sets.eligible(j) & member[sets.es_edge])
    es_edge = new_edge[sets.es_edge[es]]
    lens, blk = _subset_rows(sets.es_ptr, sets.es_blocks, es)
    pos = bd.position[blk]
    of_es = np.repeat(np.arange(len(es)), lens)
    order = np.lexsort((pos, bd.unit[pos], of_es))                # blocks of one unit together
    pos = pos[order]
    unit = bd.unit[pos]
    first = np.ones(len(pos), dtype=bool)
    first[1:] = (of_es[1:] != of_es[:-1]) | (unit[1:] != unit[:-1])
    row_of = np.cumsum(first) - 1
    n_rows = int(first.sum())
    n_qc = bd.n_qc[pos].astype(float)
    w = n_qc / np.bincount(row_of, weights=n_qc, minlength=n_rows)[row_of]
    n_in = bd.n_in_cap[pos]
    # each gene's in-cap detection in the block: a one-gene quantity of the block sums
    a = mg.read_block_sums(mg.paths(dataset, src.marginals)["sums"], names=("n_cells", "n_nonzero"))
    tf_ids, edge_tf = np.unique(sets.tf[edge], return_inverse=True)
    tg_ids, edge_target = np.unique(sets.target[edge], return_inverse=True)
    n_cells = a["n_cells"][bd.block].astype(float)
    nz = a["n_nonzero"][bd.block]
    nz_tf, nz_tg = nz[:, gene_columns(dataset, tf_ids, src)], nz[:, gene_columns(dataset, tg_ids, src)]
    e_of_blk = es_edge[of_es]
    return Incidence(
        j=int(j), blocks=bd, edge=edge, tf=sets.tf[edge], target=sets.target[edge],
        edge_tf=edge_tf.astype(np.int32), edge_target=edge_target.astype(np.int32), n_tf=len(tf_ids),
        n_target=len(tg_ids), es_ptr=_ptr(np.bincount(es_edge, minlength=len(edge))),
        es_state=sets.es_state[es].astype(np.int32), es_donors=sets.es_donors[es].astype(np.int32),
        row_ptr=_ptr(np.bincount(of_es[first], minlength=len(es))), row_unit=unit[first].astype(np.int32),
        row_donor=bd.donor[pos][first], row_donor_state=bd.donor_state[pos][first],
        row_v0=np.bincount(row_of, weights=w ** 2 / (n_in - 3.0), minlength=n_rows),
        blk_ptr=_ptr(np.bincount(row_of, minlength=n_rows)), blk_block=pos.astype(np.int32),
        blk_n=n_in.astype(np.int32), blk_n_qc=bd.n_qc[pos].astype(np.int32), blk_w=w,
        blk_d_tf=nz_tf[pos, edge_tf[e_of_blk]] / n_cells[pos],
        blk_d_target=nz_tg[pos, edge_target[e_of_blk]] / n_cells[pos])


# ----------------------------------------------------------------------------
# S5: profile edges and their designs (sim.cond_s5)
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Profile:
    """One profile edge and its design.  ``profile_id`` is the index of the draw ('000' to '199'); ``edge`` the
    row of the pair in the dataset's E_ref list.  Per eligible edge-state (K_e of them): ``states`` (codes into
    the block design's states), ``n_donors``, and the state_genes detection, R_hat and mean log1p expression of
    the TF and of the target.  The passing label blocks of state i are ``blocks[block_ptr[i]:block_ptr[i + 1]]``
    (positions in the block design, sorted by unit)."""
    profile_id: str
    edge: int
    tf: str
    target: str
    states: np.ndarray
    n_donors: np.ndarray
    blocks: np.ndarray
    block_ptr: np.ndarray
    det_tf: np.ndarray
    det_target: np.ndarray
    r_tf: np.ndarray
    r_target: np.ndarray
    mean_x_tf: np.ndarray
    mean_x_target: np.ndarray


@dataclass(frozen=True)
class ProfileCells:
    """The in-cap cells of a profile's passing blocks, block-major: per cell its libraries, 10X run code and the
    codes of its block (index into ``Profile.blocks``), state (index into ``Profile.states``), unit and donor."""
    lib_decontx: np.ndarray
    lib_raw: np.ndarray
    run: np.ndarray
    block: np.ndarray
    state: np.ndarray
    unit: np.ndarray
    donor: np.ndarray


@dataclass(frozen=True)
class S5Design:
    """The profiles of one S5 arm ('immune' or 'lung') with the block and cell design they index; ``j`` is the
    donor threshold of the eligible edge-states and ``label`` the stream of the draw."""
    arm: str
    j: int
    label: str
    blocks: BlockDesign
    cells: CellDesign
    profiles: tuple[Profile, ...]

    def profile_cells(self, p: Profile) -> ProfileCells:
        ptr = self.cells.cell_ptr
        n = ptr[p.blocks + 1] - ptr[p.blocks]
        idx = np.repeat(ptr[p.blocks] - _ptr(n)[:-1], n) + np.arange(int(n.sum()))
        blk = np.repeat(np.arange(len(p.blocks)), n)
        state_of_block = np.repeat(np.arange(len(p.states)), np.diff(p.block_ptr))
        return ProfileCells(lib_decontx=self.cells.lib_decontx[idx], lib_raw=self.cells.lib_raw[idx],
                            run=self.cells.run[idx], block=blk, state=state_of_block[blk],
                            unit=self.blocks.unit[p.blocks][blk], donor=self.blocks.donor[p.blocks][blk])


def profile_label(arm: str) -> str:
    """The stream of the profile draw: ``sim.cond.s5.profiles``; the lung-like arm draws on
    ``sim.cond.s5lung.profiles``."""
    return labels.sub(labels.cell_label("cond", "s5" if arm == PRIMARY else "s5lung"), "profiles")


def draw_profiles(n_edges: int, label: str, n: int = N_PROFILES) -> np.ndarray:
    """``n`` distinct indices of 0..n_edges - 1, uniformly without replacement, in the order drawn."""
    if n_edges < n:
        raise ValueError(f"{n} profiles cannot be drawn from {n_edges} edges")
    return common.rng(label).choice(n_edges, size=n, replace=False)


def s5_design(j: int | None = None, arm: str = PRIMARY, src: Sources | None = None,
              n_profiles: int = N_PROFILES) -> S5Design:
    """The S5 design of one arm: ``n_profiles`` edges drawn from E1 at J_min = ``j`` (arm 'immune') or from the
    lung pairs (arm 'lung', where ``j`` is the lung rule's 4 donors), each with its eligible edge-states, their
    passing label blocks and the per-state marginals of its two genes; profile r is the r-th edge drawn."""
    src = src or sources()
    if arm not in (PRIMARY, LUNG):
        raise ValueError(f"not an S5 arm: {arm!r}")
    sets = ds.read_sets(arm, src.sets)
    j = sets.thresholds[0] if arm == LUNG else j
    if j not in sets.thresholds:
        raise ValueError(f"{arm}: {j!r} is not a donor threshold of the stored sets {sets.thresholds}")
    j = int(j)
    bd = block_design(sets)
    label = profile_label(arm)
    member = np.flatnonzero(sets.members(j))
    drawn = member[draw_profiles(len(member), label, n_profiles)]
    ok = sets.eligible(j)
    first = np.searchsorted(sets.es_edge, np.arange(sets.n_edges + 1))            # edge-states are sorted by edge
    a, b = gene_columns(arm, sets.tf, src), gene_columns(arm, sets.target, src)
    sg = state_gene_arrays(arm, sets.states, src)
    profiles = []
    for i, e in enumerate(drawn):
        es = np.arange(first[e], first[e + 1])
        es = es[ok[es]]
        lens, blk = _subset_rows(sets.es_ptr, sets.es_blocks, es)
        pos = bd.position[blk]
        of_es = np.repeat(np.arange(len(es)), lens)
        pos = pos[np.lexsort((pos, bd.unit[pos], of_es))]
        k = sets.es_state[es]
        profiles.append(Profile(
            profile_id=f"{i:03d}", edge=int(e), tf=str(sets.tf[e]), target=str(sets.target[e]),
            states=k.astype(np.int32), n_donors=sets.es_donors[es].astype(np.int32), blocks=pos, block_ptr=_ptr(lens),
            det_tf=sg["detection"][k, a[e]], det_target=sg["detection"][k, b[e]], r_tf=sg["R_hat"][k, a[e]],
            r_target=sg["R_hat"][k, b[e]], mean_x_tf=sg["mean_x"][k, a[e]], mean_x_target=sg["mean_x"][k, b[e]]))
    return S5Design(arm=arm, j=j, label=label, blocks=bd, cells=cell_design(bd, src), profiles=tuple(profiles))
