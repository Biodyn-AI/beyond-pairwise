"""Simulation truths of the C3 study: theta_true(k) and theta^cal_true(k) as resumable units of work, their
assembly with Monte Carlo errors and lower limits, and the per-rep oracle.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``):

* ``sim.motifs_truth``: theta_true(k) and theta^cal_true(k) = a generator term minus an N4 term.  The generator
  term is taken over generator datasets that share the target's parameter parts and draw every other part afresh;
  the N4 term over 200 datasets of the target's n drawn from the N4_k fit to a large generator dataset with the
  same parameter parts.  Arm A (one parameter draw per cell): 200 generator datasets = the cell's R replicate
  datasets plus 200 - R fresh ones; for every k passed, the N4 term = the mean over the large datasets (n = 50,000;
  two, four in A4) of each one's term; the Monte Carlo error of a truth = half the absolute difference of the two
  per-dataset terms (the SD of the four over 2); in A4 the lower 95% limit = the truth minus
  t_(3, 0.975) sqrt(s_N^2 / 4 + s_gen^2).  Arm M (parameters per replicate): per-rep truths from 50 fresh generator
  datasets and one large dataset (n = 25,000), and the per-rep oracle (:func:`oracle`).
* ``sim.motifs_streams``: the truth streams.  A fresh generator dataset draws its inner graphs on
  ``<dataset>.n3b.deg<jj>.kap<kkk>``; the N4 datasets of a large dataset draw on ``<large dataset>.n4.k<kk>.rep<bbb>``
  and their inner graphs on ``<large dataset>.n4cal.k<kk>.rep<bbb>.deg<jj>.kap<kkk>``; tie keys on
  ``<dataset>.tie_key``.
* ``motifs.estimands`` E2, E3, E5 and ``motifs.n4`` (5): an N4 dataset is a replicate of step (5) with the zero
  fractions and the tie keys of the large dataset and the ranking method of the cell (the outcome of its PIT pilot,
  passed in as ``ranks``); (9): for the score S2 the fit is the within-block fit to the large dataset and the 200
  datasets have the block design of an arm-A dataset (``n4w.replicate_design``).
* ``sim.motifs_metrics`` and ``motifs.primary_statistic_rule``: what reads the truths (bias, coverage, the
  cross-tables, the estimand gap, and the veto, whose input is the lower limit).
* ``sim.motifs_methods``: the N5 replicates whose triangle counts :func:`oracle` takes; S2 at kappa = 10.

Forms of the two terms.  For a set of datasets with triangle counts Tri and N3b means E_N3b[Tri | G] (20 inner
graphs each), :func:`summary` gives the log of the mean and the mean of the logs, of Tri and of the ratio
Tri / E_N3b[Tri | G], each with its standard error over the datasets (delta method for the log of a mean).  The
truths use: theta_true = log mean Tri (generator) - log mean Tri* (N4), the form of E2; theta^cal_true = log of the
mean ratio (generator) - mean of the log ratio (N4), the N4 term in the form of E3.  The table of :func:`assemble`
holds both forms of both terms, so that every other combination can be printed.

Units of work.  :func:`units` lists the work of a cell: generator batches (one file of per-dataset counts each) and
one unit per (large dataset, k, score).  :func:`run_unit` computes a unit and writes one parquet file under
``<root>/truth/<arm>_<cell>/`` (a temporary name, then a rename), so a unit exists whole or not at all and an
interrupted run resumes; a unit whose file exists is read, not recomputed.  A large dataset is generated once per
process for all its units: its latent correlation, tie keys and, for S2, its within-block sums are kept (about
20 to 40 MB) and the expression matrix is dropped at once; one large dataset is kept at a time, so
:func:`shard` gives all units of a large dataset to one process.  :func:`assemble` reads the files of a cell.

Unfinished truths.  A truth is a truth only when every unit that the design gives it is there: all generator
batches (200 datasets in arm A, 50 for a replicate of arm M) and a unit of every large dataset of the cell at the
row's k and score (two, four in A4, one in arm M), each with its 200 N4 datasets.  :func:`assemble` marks each row
in the column ``complete``; in a row that is not complete the truth, its Monte Carlo error and its lower limit are
NaN, while the terms computed so far and their counts stay.  :func:`incomplete` lists such rows with what they lack.

Readings, where the texts are silent:

* A zero triangle count enters a mean as 0 and has no log: it is counted (``n_zero``) and the mean of logs is taken
  over the other datasets.  A positive count over an N3b mean that is not positive has no ratio: it is counted
  (``n_undefined``) and left out of both forms of the ratio.  A truth with such a dataset is ``flagged``.
* A replicate dataset of arm A is generated again from its labels; its 20 inner graphs are the first 20 of its
  full-data N3b graph labels of the score S1 (``graph_null.s1.kap<kkk>.n3b.g0000`` to ``g0019``).  Every chain of
  a truth runs 100 |E| attempts: truth datasets run no mixing rule.
* S2 (cell A1): the S2 network of each of the 200 generator datasets with its own donor x state blocks and the
  inner-graph labels of S1; the N4^W datasets read the draws and the inner-graph labels of the S1 datasets with the
  same index, and all have one block design, the donor x state counts of an arm-A dataset in the order donor,
  then state (the rows of a draw are exchangeable).
* The Monte Carlo error and the lower limit are written for any number J of large datasets: SD / sqrt(J) (half the
  absolute difference at J = 2, the SD over 2 at J = 4) and t_(J - 1, 0.975) sqrt(s_N^2 / J + s_gen^2); the limit is
  reported only where a cell has more than two large datasets (A4).  They use the per-dataset N4 terms in the
  form that the truth uses.  ``n4_se`` is the standard error of the N4 term over its N4 datasets, the large
  datasets held fixed.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, NamedTuple, Sequence

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from sagmb import common
from sagmb.motifs import copula, graph, n4, n4w, scores
from sagmb.motifs.streams import Streams
from sagmb.sim.motifs import design, generator

FACTOR = 100                        # attempts per edge of every N3b chain of a truth (no mixing rule)
N4_WIDTH = 3                        # rep<bbb>: the index of the N4 datasets of a large dataset
GEN_BATCH = {"A": 25, "M": 50}      # generator datasets per unit of work
SCORES = ("s1", "s2")
STATISTICS = (("theta", "tri", "log_mean"), ("theta_cal", "ratio", "mean_log"))   # statistic, quantity, N4 form
FOLDER = "truth"

# one row per dataset and budget in a unit file
COLUMNS = ("arm", "cell", "rep", "source", "big", "k", "score", "kappa", "K", "dataset", "index", "tri",
           "null_mean", "n_const", "ranks", "iterations", "converged", "n_heywood", "n_nonpositive")
TERM_COLUMNS = ("arm", "cell", "rep", "score", "kappa", "source", "big", "k", "quantity", "log_mean",
                "log_mean_se", "mean_log", "mean_log_se", "n", "n_zero", "n_undefined", "ranks")
TABLE_COLUMNS = ("arm", "cell", "rep", "score", "kappa", "k", "statistic", "truth", "gen_term", "gen_se", "n4_term",
                 "n4_se", "mc_error", "lower", "n_big", "n4_sd", "gen_log_mean", "gen_log_mean_se", "gen_mean_log",
                 "gen_mean_log_se", "n4_log_mean", "n4_log_mean_se", "n4_mean_log", "n4_mean_log_se",
                 "truth_log_mean", "truth_mean_log", "gen_n", "gen_n_zero", "gen_n_undefined", "n4_n", "n4_n_zero",
                 "n4_n_undefined", "flagged", "ranks", "complete")
INCOMPLETE_COLUMNS = TABLE_COLUMNS[:7] + ("gen_datasets", "gen_planned", "n_big", "big_planned", "missing")
_INT_COLUMNS = ("rep", "big", "k", "iterations", "n_heywood", "n_nonpositive")


# ----------------------------------------------------------------------------
# Terms: the log of a mean and the mean of logs over datasets
# ----------------------------------------------------------------------------


class Stat(NamedTuple):
    """A non-negative quantity over datasets: the log of its mean and the mean of its logs with their standard
    errors, the number of datasets with a value, of those with the value 0 and of those without a value."""
    log_mean: float
    log_mean_se: float
    mean_log: float
    mean_log_se: float
    n: int
    n_zero: int
    n_undefined: int


def summary(values) -> Stat:
    """The two forms of a term from one value per dataset (a count or a ratio; NaN = no value).

    ``log_mean`` = log of the mean over the datasets with a value, zeros included, with the delta-method standard
    error sd / (sqrt(n) mean); NaN when the mean is 0.  ``mean_log`` = the mean of the logs over the datasets with a
    positive value, with sd(log) / sqrt(n_positive).  SDs have the divisor n - 1; a standard error over one
    dataset is NaN.
    """
    x = np.asarray(values, dtype=np.float64).ravel()
    v = x[np.isfinite(x)]
    if np.any(v < 0):
        raise ValueError("a count or a ratio is not negative")
    pos = v[v > 0]
    n, n_pos = int(v.size), int(pos.size)
    log_mean = log_mean_se = mean_log = mean_log_se = math.nan
    if n_pos:
        mean = float(v.mean())
        log_mean = math.log(mean)
        if n > 1:
            log_mean_se = float(v.std(ddof=1)) / (math.sqrt(n) * mean)
        logs = np.log(pos)
        mean_log = float(logs.mean())
        if n_pos > 1:
            mean_log_se = float(logs.std(ddof=1)) / math.sqrt(n_pos)
    return Stat(log_mean, log_mean_se, mean_log, mean_log_se, n, n - n_pos, int(x.size) - n)


def ratios(tri, null_mean) -> np.ndarray:
    """Tri / E_N3b[Tri | G] per dataset: 0 for a zero count, NaN (no value) for a positive count over a mean that
    is not positive or not finite."""
    tri = np.asarray(tri, dtype=np.float64)
    null = np.asarray(null_mean, dtype=np.float64)
    out = np.full(tri.shape, np.nan)
    ok = (tri > 0) & np.isfinite(null) & (null > 0)
    out[ok] = tri[ok] / null[ok]
    out[tri == 0] = 0.0
    return out


def mc_error(per_big) -> float:
    """The Monte Carlo error of a truth from the N4 terms of its J large datasets: SD / sqrt(J), which is half the
    absolute difference of two terms and the SD of four over 2.  NaN with fewer than two terms."""
    t = np.asarray(per_big, dtype=np.float64).ravel()
    if t.size < 2 or not np.all(np.isfinite(t)):
        return math.nan
    return float(t.std(ddof=1)) / math.sqrt(t.size)


def lower_limit(truth: float, per_big, se_gen: float, level: float = 0.95) -> float:
    """The lower limit of a truth: truth - t_(J - 1, (1 + level) / 2) sqrt(s_N^2 / J + s_gen^2), s_N the SD of the
    J per-dataset N4 terms and s_gen the standard error of the generator term (four terms and t_(3, 0.975) in A4).
    NaN with fewer than two terms or a non-finite input."""
    t = np.asarray(per_big, dtype=np.float64).ravel()
    if t.size < 2 or not (np.all(np.isfinite(t)) and math.isfinite(truth) and math.isfinite(se_gen)):
        return math.nan
    q = float(sp_stats.t.ppf(0.5 + level / 2.0, t.size - 1))
    return float(truth) - q * math.sqrt(float(t.var(ddof=1)) / t.size + float(se_gen) ** 2)


def oracle(cell, gen_term: float, n5_tri=None) -> float:
    """The per-rep oracle theta^oracle_r = the rep's generator term (log mean Tri over its generator datasets, the
    ``gen_term`` of its theta row) minus log mean Tri over the rep's N5 replicates ``n5_tri``; 0 by definition in a
    regulation-none cell, where N5 is not run.  NaN when the N5 mean is 0 or there is no N5 count."""
    if cell.regulation == "none":
        return 0.0
    if n5_tri is None:
        return math.nan
    return float(gen_term) - summary(n5_tri).log_mean


# ----------------------------------------------------------------------------
# Sizes, budgets and labels
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Sizes:
    """Sizes of a truth run: ``n_gen`` generator datasets of a generator term, ``n_big`` cells of a large
    dataset, ``n_n4`` N4 datasets per large dataset and k, ``n_inner`` inner N3b graphs per dataset and ``batch``
    generator datasets per unit of work."""
    n_gen: int
    n_big: int
    n_n4: int
    n_inner: int
    batch: int


def sizes(cell) -> Sizes:
    """The sizes of ``sim.motifs_truth``: 200 generator datasets, 50,000 cells in arm A; 50 and 25,000 in arm M;
    200 N4 datasets and 20 inner graphs."""
    _check_arm(cell)
    n_gen = (cell.R if cell.arm == "A" else 0) + len(design.truth_gen(cell))
    return Sizes(n_gen, design.TRUTH_BIG_N[cell.arm], design.TRUTH_N4, design.B_DEG, GEN_BATCH[cell.arm])


def _check_arm(cell) -> None:
    if cell.arm not in ("A", "M"):
        raise ValueError(f"{cell.label}: truths are defined in arms A and M")


def kappas(cell, score: str = "s1") -> tuple:
    """The budgets of a truth: 10 and 2.5 for S1 in arm A, 10 for S1 in arm M and for S2."""
    if score not in SCORES:
        raise ValueError(f"score must be one of {SCORES}, not {score!r}")
    if score == "s1" and cell.arm == "A":
        return (design.KAPPA_PRIMARY, 2.5)
    return (design.KAPPA_PRIMARY,)


def _address(cell, kind: str, rep: int | None, index: int) -> tuple[int | None, int | None]:
    """The arguments (r, j) of ``design.dataset_label`` for dataset ``index`` of a kind: a replicate, a fresh
    generator dataset or a large dataset, of the cell (arm A) or of replicate ``rep`` (arm M)."""
    if kind == "rep":
        return index, None
    if cell.arm == "A":
        return None, index
    return rep, (index if kind == "truth_gen" else None)


def generator_inner(streams: Streams, replicate: bool, score: str, cell, n_inner: int) -> dict[int, list[str]]:
    """Budget K -> the labels of the inner N3b graphs of a generator dataset: for a replicate dataset the first
    ``n_inner`` of its full-data N3b graph labels of S1, for a fresh one its ``n3b`` labels (both scores)."""
    out = {}
    for kappa in kappas(cell, score):
        if replicate:
            labels = [streams.graph_null("s1", kappa, "n3b", g) for g in range(n_inner)]
        else:
            labels = [streams.n3b_inner(j, kappa) for j in range(n_inner)]
        out[graph.budget(kappa, cell.n_tf)] = labels
    return out


def block_design(inputs, n: int) -> np.ndarray:
    """The block of each cell of an arm-A dataset of ``n`` cells, int64 ``(n,)``: the donor x state counts
    ``inputs.composition(n)`` in the order donor, then state, with the code donor x C + state of the generator."""
    comp = np.asarray(inputs.composition(int(n)), dtype=np.int64)
    return np.repeat(np.arange(comp.size, dtype=np.int64), comp.ravel())


# ----------------------------------------------------------------------------
# Datasets: parameters, the network of a generator dataset, a large dataset
# ----------------------------------------------------------------------------


class Within(NamedTuple):
    """The within-block part of a large dataset that the N4^W fits at every k share (``motifs.n4`` (9)): the
    latent correlation of the pooled padded scores, the pooled zero fractions and the block layout."""
    lat: copula.Latent
    ids: np.ndarray
    n_b: np.ndarray
    rows: np.ndarray
    starts: np.ndarray
    nonzero: np.ndarray
    elig: np.ndarray


class Big(NamedTuple):
    """What is kept of a large dataset: its label, the latent correlation with the zero fractions (shared by the
    fits at every k), its tie keys, the within-block part (None unless asked) and the generator's record."""
    label: str
    lat: copula.Latent
    keys: np.ndarray
    within: Within | None
    info: dict


_CACHE: dict = {"params": None, "big": None}


def clear_cache() -> None:
    """Forget the parameters and the large dataset that this process keeps."""
    _CACHE.update(params=None, big=None)


def parameters(cell, rep: int | None, inputs) -> generator.Params:
    """The parameter parts of a truth's target: the one draw of an arm-A cell, or those of replicate ``rep`` of an
    arm-M cell.  The last result is kept."""
    hit = _CACHE["params"]
    if hit is not None and hit[0] == cell and hit[1] == rep and hit[2] is inputs:
        return hit[3]
    params = generator.parameters(cell, design.parts(cell, "rep", 0 if cell.arm == "A" else rep), inputs)
    _CACHE["params"] = (cell, rep, inputs, params)
    return params


def network_stats(X: np.ndarray, n_tf: int, keys: np.ndarray, score: str, inner: Mapping[int, Sequence[str]],
                  block: np.ndarray | None = None) -> n4.Rep:
    """Tri of the observed network of a dataset at the budgets of ``inner`` (K -> the labels of its inner N3b
    graphs) and the N3b mean of Tri over those graphs: S1 of all cells, or S2 with the blocks ``block``; the
    constant-gene rule; the top-K graphs from one selection with the tie keys ``keys``."""
    excluded = graph.constant_genes(X)
    S = scores.s1(X, n_tf) if score == "s1" else scores.s2(X, block, n_tf).S
    return n4.score_stats(S, excluded, n_tf, keys, list(inner), inner, FACTOR)


def within_blocks(X: np.ndarray, block: np.ndarray) -> Within:
    """The steps of the N4^W fit that do not depend on k, as ``n4w.fit`` takes them: padded within-block normal
    scores, their pooled cross-products, the pooled correlation and zero fractions, the bridge."""
    lay = scores.block_layout(block)
    if lay.n_b.size == 0:
        raise ValueError("no block with at least 10 cells")
    nonzero = n4w.block_nonzero(X, lay)
    elig = scores.eligible(nonzero, lay.n_b)
    C = n4w.cross_products(n4w.block_scores(X, lay, elig))
    RW, constant = n4w.pooled_corr(C)
    del C
    lat = copula.latent_from_corr(RW, n4w.pooled_pi(nonzero, lay.n_b, elig), int(lay.n_b.sum()),
                                  int(np.count_nonzero(constant)))
    return Within(lat, lay.ids, lay.n_b, lay.rows, lay.starts, nonzero, elig)


def fit_within(w: Within, k: int) -> n4w.ModelW:
    """The N4^W fit at ``k`` from the shared part of :func:`within_blocks`: the model of ``n4w.fit`` on the same
    data, without its padded scores and sums (no fold is made from it)."""
    fac = copula.factor(w.lat.rho, k)
    info = n4.fit_info(w.lat, fac, fac.lam)
    info.update(n_blocks=int(w.n_b.size), n_ineligible=int(np.count_nonzero(~w.elig.any(axis=0))))
    return n4w.ModelW(w.lat.rho, w.lat.pi, fac.lam, fac.psi, int(fac.k), int(w.lat.n), info, w.ids, w.n_b, w.rows,
                      w.starts, w.nonzero, w.elig, None, None)


def prepare_big(cell, rep: int | None, j: int, inputs, n_big: int, blocks: bool = False) -> Big:
    """Large dataset ``j`` of a truth (of the cell in arm A, of replicate ``rep`` in arm M) with ``n_big`` cells:
    generated, reduced to :class:`Big` and dropped.  The last one is kept, so the units of a large dataset that
    follow each other in a process share one generation and one latent correlation."""
    r, jj = _address(cell, "truth_big", rep, j)
    label = design.dataset_label(cell, "truth_big", r, jj)
    hit = _CACHE["big"]
    if (hit is not None and hit[0] == (cell, label, int(n_big)) and hit[1] is inputs
            and (hit[2].within is not None or not blocks)):
        return hit[2]
    _CACHE["big"] = None                                   # release the previous one before the next is drawn
    ds = generator.dataset(cell, parameters(cell, rep, inputs), design.parts(cell, "truth_big", r, jj), inputs,
                           n=int(n_big), counts=False)
    lat = copula.latent(ds.X)
    keys = graph.tie_keys(Streams(label).tie_key(), cell.n_tf, cell.p)
    within = within_blocks(ds.X, ds.block) if blocks else None
    info = {"n": int(n_big), "zero_cells": int(ds.info["zero_cells"]), "alpha_low": int(ds.info["alpha_low"]),
            "alpha_high": int(ds.info["alpha_high"])}
    big = Big(label, lat, keys, within, info)
    _CACHE["big"] = ((cell, label, int(n_big)), inputs, big)
    return big


# ----------------------------------------------------------------------------
# Units of work
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Unit:
    """One unit of work of a truth.

    ``kind`` 'gen': a batch of generator datasets, ``datasets`` = (kind of dataset, its index, its position among
    the generator datasets of the term) and ``scores`` the scores computed on each.  ``kind`` 'n4': the ``n_n4``
    N4 datasets at ``k`` from the fit to large dataset ``big`` (``n_big`` cells) for the one score of ``scores``;
    ``blocks``: the within-block part of the large dataset is prepared with it (a unit of the same large dataset
    needs it).  ``rep``: the replicate of an arm-M truth, None in arm A.  ``stem``: the file name of the unit.
    """
    cell: design.Cell
    kind: str
    stem: str
    rep: int | None = None
    scores: tuple = ("s1",)
    datasets: tuple = ()
    big: int | None = None
    k: int | None = None
    n_big: int = 0
    n_n4: int = 0
    n_inner: int = design.B_DEG
    blocks: bool = False

    @property
    def name(self) -> str:
        """``<arm>_<cell>/<stem>``: the unit's file under the truth folder, without its suffix."""
        return f"{self.cell.arm}_{self.cell.name}/{self.stem}"

    @property
    def group(self) -> str:
        """Units of one group belong in one process: the label of the large dataset; a generator batch is its
        own group."""
        if self.kind == "gen":
            return self.name
        return design.dataset_label(self.cell, "truth_big", *_address(self.cell, "truth_big", self.rep, self.big))


def _k_list(ks) -> list[int]:
    if isinstance(ks, (int, np.integer)):
        ks = [ks]
    out = sorted({int(k) for k in ks})
    if any(not 0 <= k <= 99 for k in out):
        raise ValueError(f"k must lie in 0..99, not {out}")
    return out


def units(cell, ks, ks_s2: Iterable[int] = (), size: Sizes | None = None, s2: bool | None = None) -> list[Unit]:
    """The units of work of the truths of ``cell``, in an order that keeps the units of a large dataset together.

    Arm A: ``ks`` = the k values at which S1 truths are wanted (the k* values realised in the cell and, in A1 and
    A2, the realised values of the k member) and ``ks_s2`` those of the S2 truths (the k* values realised on the
    replicates with S2); the units are the batches of the 200 generator datasets (the cell's R replicate datasets,
    then the fresh ones) and one unit per large dataset, k and score.  ``s2``: whether the generator batches also
    take the S2 network (default: where the cell has S2 rows or ``ks_s2`` is not empty).  Arm M: ``ks`` maps a
    replicate with a truth to its own k* (or to several k); the units of a replicate are its generator batch and
    one unit per k on its one large dataset.  ``size`` replaces the sizes of the key (tests).  The truths are
    computed for exactly the k values passed.
    """
    _check_arm(cell)
    size = sizes(cell) if size is None else size
    out: list[Unit] = []

    def batches(rep, datasets, scores_):
        prefix = "" if rep is None else f"rep{rep:03d}."
        for i in range(0, len(datasets), size.batch):
            out.append(Unit(cell, "gen", f"{prefix}gen.b{i // size.batch:03d}", rep, scores_,
                            tuple(datasets[i:i + size.batch]), n_inner=size.n_inner))

    def fits(rep, j, k, score, blocks):
        stem = f"big{j}.k{k:02d}.{score}" if rep is None else f"rep{rep:03d}.big.k{k:02d}.{score}"
        out.append(Unit(cell, "n4", stem, rep, (score,), (), j, k, size.n_big, size.n_n4, size.n_inner, blocks))

    if cell.arm == "A":
        if isinstance(ks, Mapping):
            raise ValueError(f"{cell.label}: arm A takes the k values of the cell, not a mapping")
        k1, k2 = _k_list(ks), _k_list(ks_s2)
        with_s2 = (len(design.reps(cell, "s2")) > 0 or bool(k2)) if s2 is None else bool(s2)
        n_rep = min(cell.R, size.n_gen)
        datasets = [("rep", r, r) for r in range(n_rep)]
        datasets += [("truth_gen", j, n_rep + j) for j in range(size.n_gen - n_rep)]
        batches(None, datasets, SCORES if with_s2 else SCORES[:1])
        for j in design.truth_big(cell):
            for k in sorted(set(k1) | set(k2)):
                for score, wanted in zip(SCORES, (k1, k2)):
                    if k in wanted:
                        fits(None, j, k, score, bool(k2))
        return out
    if not isinstance(ks, Mapping) or len(_k_list(ks_s2)) or s2:
        raise ValueError(f"{cell.label}: arm M takes a mapping replicate -> k* and has no S2 truth")
    for rep in sorted(int(r) for r in ks):
        design.dataset_label(cell, "truth_big", rep)             # refuses a replicate without a truth
        batches(rep, [("truth_gen", j, j) for j in range(size.n_gen)], SCORES[:1])
        for k in _k_list(ks[rep]):
            fits(rep, 0, k, "s1", False)
    return out


def shard(work: Sequence[Unit], i: int, n: int) -> list[Unit]:
    """The units of shard ``i`` of ``n``: whole groups (:attr:`Unit.group`) in turn, so that one process holds all
    units of a large dataset."""
    if not 0 <= int(i) < int(n):
        raise ValueError(f"shard {i} of {n}")
    groups = list(dict.fromkeys(u.group for u in work))
    mine = {g for pos, g in enumerate(groups) if pos % int(n) == int(i)}
    return [u for u in work if u.group in mine]


def truth_dir(root) -> Path:
    """``<root>/truth``; ``root`` is the output folder of the C3 simulation."""
    return Path(root) / FOLDER


def unit_path(root, unit: Unit) -> Path:
    """The file of a unit: ``<root>/truth/<arm>_<cell>/<stem>.parquet``."""
    return truth_dir(root) / f"{unit.name}.parquet"


def done(root) -> set[str]:
    """The names (:attr:`Unit.name`) of the units whose file exists under ``root``."""
    base = truth_dir(root)
    return {f"{f.parent.name}/{f.name[:-len('.parquet')]}" for f in base.glob("*/*.parquet")}


def _row(unit: Unit, source: str, score: str, kappa, K: int, dataset: str, index: int, rep: n4.Rep, i: int,
         ranks: str = "", info: dict | None = None) -> dict:
    cell, info = unit.cell, info or {}
    return {"arm": cell.arm, "cell": cell.name, "rep": unit.rep, "source": source,
            "big": unit.big if source == "n4" else None, "k": unit.k if source == "n4" else None, "score": score,
            "kappa": float(kappa), "K": int(K), "dataset": dataset, "index": int(index), "tri": int(rep.tri[i]),
            "null_mean": float(rep.null_mean[i]), "n_const": int(rep.n_const), "ranks": ranks,
            "iterations": info.get("iterations"), "converged": info.get("converged"),
            "n_heywood": info.get("n_heywood"), "n_nonpositive": info.get("n_nonpositive")}


def _generator_rows(unit: Unit, inputs) -> list[dict]:
    """A generator batch: each dataset is generated from its labels, and for each score the triangle count of its
    network and the N3b mean over its inner graphs are taken at every budget."""
    cell = unit.cell
    params = parameters(cell, unit.rep, inputs)
    rows = []
    for kind, index, position in unit.datasets:
        r, j = _address(cell, kind, unit.rep, index)
        label = design.dataset_label(cell, kind, r, j)
        ds = generator.dataset(cell, params, design.parts(cell, kind, r, j), inputs, counts=False)
        streams = Streams(label)
        keys = graph.tie_keys(streams.tie_key(), cell.n_tf, cell.p)
        for score in unit.scores:
            inner = generator_inner(streams, kind == "rep", score, cell, unit.n_inner)
            rep = network_stats(ds.X, cell.n_tf, keys, score, inner, ds.block)
            for i, (kappa, K) in enumerate(zip(kappas(cell, score), inner)):
                rows.append(_row(unit, "gen", score, kappa, K, label, position, rep, i))
    return rows


def _n4_rows(unit: Unit, inputs, ranks: str) -> list[dict]:
    """The N4 datasets of one large dataset at one k: the fit at k from the shared latent correlation, then each
    dataset of the target's n from its draw, with the zero fractions and tie keys of the large dataset."""
    cell, k, score = unit.cell, int(unit.k), unit.scores[0]
    big = prepare_big(cell, unit.rep, unit.big, inputs, unit.n_big, unit.blocks)
    streams = Streams(big.label)
    kaps = kappas(cell, score)
    Ks = [graph.budget(kappa, cell.n_tf) for kappa in kaps]
    if score == "s1":
        model = n4.fit(None, k, lat=big.lat)
    else:
        if big.within is None:
            raise ValueError(f"{unit.name}: an S2 unit needs the within-block part of its large dataset")
        model, block, ranks = fit_within(big.within, k), block_design(inputs, cell.n), "exact"
    rows = []
    for b in range(unit.n_n4):
        F, E = n4.draw(streams.n4(k, b, width=N4_WIDTH), cell.n, k, cell.p)
        inner = n4.inner_labels(streams, k, b, kaps, cell.n_tf, unit.n_inner, width=N4_WIDTH)
        if score == "s1":
            rep = n4.replicate(model, F, E, cell.n_tf, big.keys, Ks, ranks=ranks, inner=inner, factor=FACTOR)
        else:
            rep = n4w.replicate_design(model, F, E, block, cell.n_tf, big.keys, Ks, inner=inner, factor=FACTOR)
        for i, (kappa, K) in enumerate(zip(kaps, Ks)):
            rows.append(_row(unit, "n4", score, kappa, K, big.label, b, rep, i, ranks, model.info))
    return rows


def _frame(rows: list[dict]) -> pd.DataFrame:
    """The rows of a unit as a typed table (columns ``COLUMNS``; missing integers stay missing)."""
    t = pd.DataFrame(rows, columns=list(COLUMNS))
    for col in ("arm", "cell", "source", "score", "dataset", "ranks"):
        t[col] = t[col].astype(str)
    for col in _INT_COLUMNS:
        t[col] = pd.array([None if v is None else int(v) for v in t[col]], dtype="Int64")
    t["converged"] = pd.array([None if v is None else bool(v) for v in t["converged"]], dtype="boolean")
    for col in ("K", "index", "tri", "n_const"):
        t[col] = t[col].astype(np.int64)
    for col in ("kappa", "null_mean"):
        t[col] = t[col].astype(np.float64)
    return t


def run_unit(unit: Unit, inputs, root, ranks: str = "pit", force: bool = False) -> pd.DataFrame:
    """Compute a unit and write its file; return its rows (columns ``COLUMNS``, one row per dataset, score and
    budget: the triangle count ``tri`` and the N3b mean ``null_mean`` over the inner graphs).

    ``inputs``: the real-design inputs.  ``ranks``: the ranking method of the cell's N4 replicates, 'pit' or
    'exact' (the outcome of its PIT pilot); S2 datasets always take exact within-block midranks.  A unit whose
    file exists is read and not computed again unless ``force``.  The file is written under a temporary name and
    renamed.
    """
    if ranks not in n4.RANKS:
        raise ValueError(f"ranks must be one of {n4.RANKS}, not {ranks!r}")
    path = unit_path(root, unit)
    if force or not path.exists():
        rows = _generator_rows(unit, inputs) if unit.kind == "gen" else _n4_rows(unit, inputs, ranks)
        common.ensure_dir(path.parent)
        tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
        _frame(rows).to_parquet(tmp, index=False)
        os.replace(tmp, path)
    return pd.read_parquet(path)


# ----------------------------------------------------------------------------
# Assembly
# ----------------------------------------------------------------------------


def read(root, cell) -> pd.DataFrame:
    """The rows of every finished unit of a cell (columns ``COLUMNS``), in the order of the file names."""
    files = sorted((truth_dir(root) / f"{cell.arm}_{cell.name}").glob("*.parquet"))
    if not files:
        return _frame([])
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def _missing(values) -> pd.arrays.IntegerArray:
    """Integers with -1 for 'none' as a nullable integer column."""
    v = np.asarray(values, dtype=np.int64)
    return pd.arrays.IntegerArray(np.where(v < 0, 0, v), v < 0)


def terms(root, cell) -> pd.DataFrame:
    """The terms of the truths of a cell from its finished units, one row per (rep, score, kappa, source, large
    dataset, k, quantity): ``source`` 'gen' (the generator datasets; no large dataset, no k) or 'n4' (the N4
    datasets of one large dataset at one k); ``quantity`` 'tri' (the triangle count) or 'ratio'
    (Tri / E_N3b[Tri | G]); then the fields of :class:`Stat` and the ranking method of the N4 datasets."""
    raw = read(root, cell)
    if raw.empty:
        return pd.DataFrame({c: [] for c in TERM_COLUMNS})
    by = ["rep", "score", "kappa", "source", "big", "k"]
    work = raw.assign(**{c: raw[c].fillna(-1).astype(np.int64) for c in ("rep", "big", "k")})
    out = []
    for key, g in work.groupby(by, sort=True):
        tri = g["tri"].to_numpy(dtype=np.float64)
        for quantity, values in (("tri", tri), ("ratio", ratios(tri, g["null_mean"].to_numpy()))):
            out.append((cell.arm, cell.name) + tuple(key) + (quantity,) + tuple(summary(values))
                       + ("+".join(sorted(set(g["ranks"]) - {""})),))
    t = pd.DataFrame(out, columns=["arm", "cell"] + by + list(TERM_COLUMNS[8:]))
    t = t.sort_values(["rep", "score", "kappa", "source", "big", "k"], ascending=[True, True, False, True, True, True],
                      kind="stable", ignore_index=True)
    for c in ("rep", "big", "k"):
        t[c] = _missing(t[c])
    return t[list(TERM_COLUMNS)]


def _shortfall(gen_have: int, n4_have: Mapping[int, int], size: Sizes, bigs: Sequence[int]) -> list[str]:
    """What a truth lacks against its design, as phrases; empty when it is complete: ``size.n_gen`` generator
    datasets (all batches), a unit of every large dataset of ``bigs`` at the row's k and score, each with its
    ``size.n_n4`` N4 datasets, and no dataset outside the design.  ``gen_have``: the generator datasets present;
    ``n4_have``: large dataset -> its N4 datasets present."""
    out = []
    if gen_have != size.n_gen:
        out.append(f"generator datasets: {gen_have} of {size.n_gen}")
    absent = [j for j in bigs if j not in n4_have]
    if absent:
        out.append(f"large datasets without a unit: {', '.join(str(j) for j in absent)} (of {len(bigs)})")
    for j in sorted(n4_have):
        if j not in bigs:
            out.append(f"large dataset {j} is not in the design")
        elif n4_have[j] != size.n_n4:
            out.append(f"large dataset {j}: {n4_have[j]} of {size.n_n4} N4 datasets")
    return out


def _assembled(root, cell, size: Sizes | None) -> tuple[pd.DataFrame, list[tuple]]:
    """The table of :func:`assemble` and, for each of its rows, (generator datasets present, generator datasets
    planned, large datasets planned, what the row lacks)."""
    t = terms(root, cell)
    rows, notes = [], []
    if len(t):
        size = sizes(cell) if size is None else size
        bigs = tuple(design.truth_big(cell))
        t = t.assign(**{c: t[c].fillna(-1).astype(np.int64) for c in ("rep", "big", "k")})
        n4_rows = t[t["source"] == "n4"]
        keys = n4_rows[["rep", "score", "kappa", "k"]].drop_duplicates().itertuples(index=False, name=None)
        for rep, score, kappa, k in keys:
            same = (t["rep"] == rep) & (t["score"] == score) & (t["kappa"] == kappa)
            for statistic, quantity, form in STATISTICS:
                gen = t[same & (t["source"] == "gen") & (t["quantity"] == quantity)]
                big = t[same & (t["source"] == "n4") & (t["k"] == k) & (t["quantity"] == quantity)].sort_values("big")
                gen_have = int((gen["n"] + gen["n_undefined"]).sum())            # every dataset of the files
                n4_have = {int(j): int(n) for j, n in zip(big["big"], big["n"] + big["n_undefined"])}
                lacks = _shortfall(gen_have, n4_have, size, bigs)
                rows.append((cell.arm, cell.name, rep, score, kappa, k, statistic)
                            + _truth_row(gen.iloc[0] if len(gen) else None, big, form, not lacks))
                notes.append((gen_have, size.n_gen, len(bigs), "; ".join(lacks)))
    out = pd.DataFrame(rows, columns=list(TABLE_COLUMNS))
    out["rep"] = _missing(out["rep"]) if len(out) else pd.array([], dtype="Int64")
    for c in ("k", "n_big", "gen_n", "gen_n_zero", "gen_n_undefined", "n4_n", "n4_n_zero", "n4_n_undefined"):
        out[c] = out[c].astype(np.int64)
    for c in ("flagged", "complete"):
        out[c] = out[c].astype(bool)
    return out, notes


def assemble(root, cell, size: Sizes | None = None) -> pd.DataFrame:
    """The truths of a cell from its finished units: one row per (rep or blank, score, kappa, k, statistic),
    columns ``TABLE_COLUMNS``.

    ``statistic`` 'theta' or 'theta_cal'.  ``gen_term`` with ``gen_se``: the generator term, the log of the mean
    of Tri (theta) or of Tri / E_N3b[Tri | G] (theta_cal) over the generator datasets, and its delta-method
    standard error.  ``n4_term``: the mean over the large datasets of each one's N4 term, the log of the mean of
    Tri* (theta) or the mean of log(Tri* / E_N3b[Tri | G*]) (theta_cal) over its N4 datasets; ``n4_se``: its
    standard error over the N4 datasets, the large datasets held fixed; ``n4_sd``: the SD of the per-dataset
    terms.  ``truth`` = ``gen_term`` - ``n4_term``.  ``mc_error``: :func:`mc_error` of the per-dataset terms (NaN
    with one large dataset).  ``lower``: :func:`lower_limit`, where the cell has more than two large datasets.
    Both forms of both terms with their standard errors (``gen_log_mean``, ``gen_mean_log``, ``n4_log_mean``,
    ``n4_mean_log``, each with ``_se``) and the truths with both terms in one form (``truth_log_mean``,
    ``truth_mean_log``).  ``gen_n``, ``n4_n``: the datasets with a value in each term (``n4_n`` summed over the
    large datasets), ``*_n_zero`` those with a zero count and ``*_n_undefined`` those without a ratio; ``flagged``:
    one of the four counts is not 0.  ``ranks``: the ranking method of the N4 datasets.

    ``complete``: True only when every unit that the design gives the row is there: all generator datasets of its
    score and budget (``n_gen`` of the sizes: 200 in arm A, 50 for a replicate of arm M), and at its k and score a
    unit of every large dataset of the cell (``design.truth_big``: two, four in A4, one in arm M) with all its
    ``n_n4`` N4 datasets, and nothing beyond them.  In a row that is not complete ``truth``, ``truth_log_mean``,
    ``truth_mean_log``, ``mc_error`` and ``lower`` are NaN, so that a truth of unfinished work is never read as
    a truth; the terms computed so far, ``n_big`` (the large datasets present) and the counts stay.
    :func:`incomplete` says what such a row lacks.  ``size``: the sizes the units were made with (default
    :func:`sizes`, those of the key; a run with other sizes passes them here).

    The table holds a row for every k with a finished N4 unit, so a k none of whose units has run has no row.
    """
    return _assembled(root, cell, size)[0]


def incomplete(root, cell, size: Sizes | None = None) -> pd.DataFrame:
    """The rows of :func:`assemble` that are not complete, with what they lack (columns ``INCOMPLETE_COLUMNS``):
    the keys of the row (``arm`` to ``statistic``), ``gen_datasets`` and ``gen_planned`` (generator datasets
    present and planned), ``n_big`` and ``big_planned`` (large datasets with a unit at the row's k and score,
    and planned) and ``missing``, the shortfalls in words, joined by '; ' ('generator datasets: 150 of 200',
    'large datasets without a unit: 3 (of 4)', 'large dataset 1: 150 of 200 N4 datasets').  Empty when every
    assembled row is complete.  A k without any finished N4 unit has no row in either table: compare
    :func:`done` with the names of :func:`units` to see units that have not run at all."""
    table, notes = _assembled(root, cell, size)
    keep = np.flatnonzero(~table["complete"].to_numpy(dtype=bool))
    out = table.iloc[keep][list(TABLE_COLUMNS[:7]) + ["n_big"]].reset_index(drop=True)
    lacks = pd.DataFrame([notes[i] for i in keep], columns=["gen_datasets", "gen_planned", "big_planned", "missing"])
    for c in ("gen_datasets", "gen_planned", "big_planned"):
        out[c] = lacks[c].astype(np.int64)
    out["missing"] = lacks["missing"].astype(str)
    return out[list(INCOMPLETE_COLUMNS)]


def _truth_row(gen, big: pd.DataFrame, form: str, complete: bool) -> tuple:
    """The columns of :func:`assemble` after ``statistic`` from the generator row (or None) and the rows of the
    large datasets; ``form`` is the form of the N4 term that the truth uses.  Without ``complete`` the truths,
    the Monte Carlo error and the lower limit are NaN."""
    nan = math.nan
    J = len(big)
    g = {c: (nan if gen is None else float(gen[c])) for c in ("log_mean", "log_mean_se", "mean_log", "mean_log_se")}
    g_n = [0 if gen is None else int(gen[c]) for c in ("n", "n_zero", "n_undefined")]
    col = {c: big[c].to_numpy(dtype=np.float64) for c in ("log_mean", "log_mean_se", "mean_log", "mean_log_se")}
    mean = {c: float(col[c].mean()) for c in ("log_mean", "mean_log")}             # NaN if a term is NaN
    se = {c: math.sqrt(float((col[c + "_se"] ** 2).sum())) / J for c in ("log_mean", "mean_log")}
    per_big = col[form]
    truth = g["log_mean"] - mean[form] if complete else nan
    b_n = [int(big[c].sum()) for c in ("n", "n_zero", "n_undefined")]
    return (truth, g["log_mean"], g["log_mean_se"], mean[form], se[form], mc_error(per_big) if complete else nan,
            lower_limit(truth, per_big, g["log_mean_se"]) if complete and J > 2 else nan, J,
            float(np.std(per_big, ddof=1)) if J > 1 else nan,
            g["log_mean"], g["log_mean_se"], g["mean_log"], g["mean_log_se"],
            mean["log_mean"], se["log_mean"], mean["mean_log"], se["mean_log"],
            g["log_mean"] - mean["log_mean"] if complete else nan,
            g["mean_log"] - mean["mean_log"] if complete else nan,
            g_n[0], g_n[1], g_n[2], b_n[0], b_n[1], b_n[2],
            bool(g_n[1] or g_n[2] or b_n[1] or b_n[2]), "+".join(sorted(set(big["ranks"]) - {""})), bool(complete))
