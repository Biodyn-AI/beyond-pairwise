"""Scenario S4a of the C1 simulation study: 200 edges that share genes, analysed at once with the application code.

A bipartite graph of 20 TFs and 100 targets is drawn once.  Each target is linked to 2 TFs and each TF to 10
targets, which gives 200 edges (TF, target).  A replicate dataset holds the counts of the 120 genes in the cells of
J = 16 donors per state and 4 states.  The latent noise of a target is built from the noise of its two TFs, so edges
that share a TF or a target share that gene's counts, and the 200 tests of a replicate are dependent.  Cell A has
only null edges; in cell B 20 edges have a scale-O contrast of 0.15 and 40 edges one of 0.05 in state 1.  Every
replicate is analysed as one family: the within-unit statistics of the 200 edges with ranks shared over the genes
of a unit, the stage-2 fit of every edge, the two-stage screen and the point-null family.

Classes of edges.  The redraw rule of the key acts on the two coefficients of a target together.  In state 1 of
cell B a target with a non-null edge is redrawn often (at the coefficient of a 0.15 edge for about four donors in
ten), and a pair passes more easily when the coefficient of the target's other edge is small.  That other edge, the
*sibling* of the non-null edge, keeps its centre atanh(0.3) in every state, but its accepted coefficients are
smaller in state 1 than in the states 2 to 4, so it has a small true contrast of its own (negative in state 1).
The edges of cell B therefore fall into five classes: ``delta_1=0.15`` (20 edges) and ``delta_1=0.05`` (40),
``sibling_of_delta_1=0.15`` (20) and ``sibling_of_delta_1=0.05`` (40), and ``null`` (the 80 edges of the 40
targets without a non-null edge, whose law is the same in every state: their true contrasts are 0 by
construction).  The true contrasts of the two sibling classes are computed on the truth units of the edge they
share a target with, on the same random numbers, and stored with them.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``):

* ``sim.cond_s4a``: the graph (stream ``sim.cond.s4a.graph``); latent target noise
  eps_b = beta_a1 eps_a1 + beta_a2 eps_a2 + sqrt(1 - beta_a1^2 - beta_a2^2) e_b; per edge and donor-state
  beta = tanh(atanh(0.3) + b_j + u_jk); a donor-state with beta_a1^2 + beta_a2^2 >= 0.95 is redrawn (counted); TFs
  at the TF calibration and targets at the target calibration (median pair); J = 16, nbar = 200; cell A (every edge
  null) and cell B (20 edges at scale-O delta_1 = 0.15 and 40 at 0.05 in state 1, no target with two non-null
  edges, stream ``sim.cond.s4a.truth``), each effect reached by bisection on the state-1 beta; R = 200; all 200
  edges analysed at once; the metrics.
* ``sim.cond_generator``: donors, unit sizes, depths, donor effects, Poisson counts, the detection rule with its
  redraws, the streams of a replicate and of its methods.
* ``sim.cond_taucal``: tau_lat of the target (tau = 0.05, rho0 = 0.3, median pair); b and u each have variance
  tau_lat^2 / 2.
* ``sim.cond_truth``: truths by Monte Carlo on common random numbers (stream ``sim.cond.truth.s4a.B``; one
  10,000-cell unit per donor; 200 donors, doubled up to 3,200 until the SE of delta_1 is at most 0.002); bisection
  with tolerance 0.002; the reachability rule with the bound beta_a1^2 + beta_a2^2 = 0.95 and the fallback to the
  high pair for every gene.
* ``sim.cond_s4b`` and ``cond.screen_multiplicity`` for the truth flags of the three families: a meaningful
  hypothesis is null when |delta_ek| <= m, a stage-1 hypothesis when max_k |delta_ek| <= m over every state of
  the edge, and a point-null hypothesis when the state means are equal.
* ``cond.scales``, ``cond.unit_variance``, ``cond.eligibility``, ``cond.unit_statistic``,
  ``cond.donor_state_value``, ``cond.stage2`` and ``cond.screen_multiplicity``: the analysis (``unit.block_z``,
  ``stage2.fit_many``, ``multiplicity.screen`` and ``multiplicity.point_null``).
* ``sim.cond_metrics``, ``shared.mc_interval``, ``sim.replicate_policy`` and ``sim.run_rules`` (ii): the records and
  the rows of the table ``sim_cond_power``.

Entry points: :func:`prepare` (the graph, the edges of cell B, the reachability check, the bisections and the true
contrasts of the sibling classes), :func:`replicate` (one replicate of a cell as record rows) and :func:`tables`
(the rows of ``sim_cond_power``).

Layout.  Genes 0..19 are the TFs and genes 20..119 the targets.  Edge 2 t + i links target t to its i-th TF (the two
TFs of a target in increasing order).  The library of a cell is the sum of its 120 gene counts and of Z.

Order of the draws of a dataset on its stream: the J donors of each state; for every pool donor the gene effects
alpha, the depth effect eta and b of every edge; for every (donor, state) u of every edge and the unit size; then,
round by round, new u for the two edges of every (unit, target) that fails the bound; then the cells of all units at
once, units sorted by donor and then by state (depth noise, the noise of the 20 TFs and the residuals of the 100
targets, counts, rest of the library); then, round by round, the cells of the units that failed the detection rule.

Records of a replicate (``sim.run_rules`` (ii)): the ``dataset`` row with ``beta_redraws``; and for the method
M2-O on scale O, with the column ``kind``: one ``units`` row (``n_units``, ``n_values``, ``n_flagged``, the mean
``tau2`` over the edges); per edge four ``contrast`` rows (``unit`` 'edge <eee> state <k>', with ``edge``,
``state``, ``edge_class`` and the fields of a contrast of ``replicate.contrast_record``, and ``call``, its stage-2
call in the two-stage screen) and one ``omnibus`` row ('edge <eee> omnibus': the fields of
``replicate.omnibus_record``, ``selected`` and ``p_edge`` of stage 1 and ``call`` of the point-null family); and
one ``families`` row (``n_family``, ``n_selected``, ``level2``, ``n_calls``, ``n_point_family``, ``n_point_calls``;
its status is the failure when the analysis of an edge failed, and the replicate then has no call).

Readings, where the texts are silent: b and u are drawn per edge; the redraw of a donor-state draws the two u of
that target again and keeps b, at most 1,000 times, after which the unit is absent; a unit passes the detection rule
when every one of its 120 genes passes, and a unit that fails has its cells drawn again; the fallback to the high
pair applies to every gene of both cells; one bisection per effect size serves every edge of that size, on truth
units that are S4a units of 10,000 cells in which the first edge of the graph carries the effect and every other
edge has the centre atanh(0.3);
the other genes of a truth unit are drawn on the sub-stream ``library`` of the truth stream, and the count of the
second TF of target 0 is split off the rest of the library on the sub-stream ``sibling``; the redraw rule applies
to the truth units as to the data; the true contrast of an edge of the class ``null`` is 0 by construction, that of
a sibling edge is the Monte Carlo value of the second edge of target 0 on the truth units, and the states 2 to 4 of
a non-null or sibling edge have the contrast -delta_1 / 3 (they share one law); an edge is a true point null only
when it is of the class ``null``, and a true interval null while its stored true contrasts lie within the margin; a
replicate with a failed edge is left out of the rates of the families and counted; the per-edge size is the
rejection rate of the state-1 contrast pooled over the edges of the class ``null`` and the replicates, with the
Korn-Graubard interval whose cluster is the replicate; the TREAT rate of a class whose true delta_1 lies within the
margin is a rejection rate inside TREAT's own null (label kind 'interval null', no Bradley label), that of the
class at 0.15 a power.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from sagmb import common
from sagmb.cond import multiplicity as M
from sagmb.cond import stage2
from sagmb.cond import stats as S
from sagmb.cond import unit as U
from sagmb.sim import intervals, labels, summary
from sagmb.sim.cond import calibrate as C
from sagmb.sim.cond import design as D
from sagmb.sim.cond import generator as G
from sagmb.sim.cond import replicate as R
from sagmb.sim.cond import tables as T
from sagmb.sim.cond import truth as TR
from sagmb.sim.store import DECIDED, UNTESTABLE, Store

SCENARIO = "s4a"
N_TF, N_TARGET = 20, 100                    # the bipartite graph; each target has 2 TFs, each TF 10 targets
BETA0 = 0.3                                 # coefficient of a null edge before the donor effects
BETA_BOUND = 0.95                           # a donor-state with beta_a1^2 + beta_a2^2 at or above it is redrawn
BETA_MAX = C.S4A_RHO_MAX                    # largest state-1 beta allowed: beta^2 + 0.3^2 = 0.95
EFFECTS = ((0.15, 20), (0.05, 40))          # cell B: scale-O delta_1 of the non-null edges, and how many
K = G.K_STATES
ATANH0 = math.atanh(BETA0)
ALPHA = float(common.PRESPECIFIED["shared"]["alpha"])
GRAPH_STREAM = labels.sub("sim.cond.s4a", "graph")
CLASS_STREAM = labels.sub("sim.cond.s4a", "truth")
METHOD, SCALE = "M2-O", "O"
CONTRAST, OMNIBUS, UNITS, FAMILIES = "contrast", "omnibus", "units", "families"
NULL = "null"
SIBLING = "sibling_of_"                     # class prefix of the other edge of a target that holds a non-null edge
INSIDE = "interval null"                    # label kind of a TREAT rate of a class inside TREAT's interval null
TABLE = D.TABLES[SCENARIO]
WORK_FILE = "sim_cond_s4a_truth.csv"
EXTRA = ["edge_class", "n_edges", "n_tests", "clusters", "design_effect", "boot_lo", "boot_hi", "edge_rate_min",
         "edge_rate_max", "fwer", "calls_mean", "false_calls_mean", "family_mean", "beta_redraws"]
COLUMNS = T.COLUMNS[TABLE] + EXTRA
INTEGERS = T.INTEGERS + ("n_edges", "n_tests", "clusters", "beta_redraws")


def class_token(effect: float, partner: float = 0.0) -> str:
    """The class of an edge by its design effect and by that of the other edge of its target (``partner``):
    'delta_1=0.05' or 'delta_1=0.15' for an edge with that effect; for an edge without one, 'null' when the other
    edge has none either, and otherwise 'sibling_of_delta_1=0.05' or 'sibling_of_delta_1=0.15'."""
    if effect != 0:
        return f"delta_1={labels.value_token(float(effect))}"
    return NULL if partner == 0 else f"{SIBLING}delta_1={labels.value_token(float(partner))}"


def partner_effects(effect) -> np.ndarray:
    """The design effect of the other edge of each edge's target (the edges 2 t and 2 t + 1 share target t)."""
    return np.asarray(effect, dtype=float).reshape(-1, 2)[:, ::-1].reshape(-1)


# ----------------------------------------------------------------------------
# The graph and the non-null edges of cell B
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Graph:
    """The bipartite graph: ``tf`` (n_target, 2) holds the two TFs of each target, in increasing order."""
    n_tf: int
    tf: np.ndarray

    @property
    def n_target(self) -> int:
        return int(self.tf.shape[0])

    @property
    def n_genes(self) -> int:
        return self.n_tf + self.n_target

    @property
    def n_edges(self) -> int:
        return 2 * self.n_target

    @property
    def edges(self) -> np.ndarray:
        """Edge list (n_edges, 2) of gene rows (TF, target): edge 2 t + i links target t to its i-th TF."""
        return np.column_stack([self.tf.ravel(), self.n_tf + np.repeat(np.arange(self.n_target), 2)])


def draw_graph(n_tf: int = N_TF, n_target: int = N_TARGET, label: str = GRAPH_STREAM) -> Graph:
    """The graph of ``sim.cond_s4a``, from its stream: a shuffled list of the 2 n_target TF slots (each TF
    2 n_target / n_tf times) is dealt two to a target; a deal that gives a target the same TF twice is drawn again."""
    if n_tf < 2 or (2 * n_target) % n_tf:
        raise ValueError("every TF needs the same number of targets and every target two distinct TFs")
    slots = np.repeat(np.arange(n_tf), 2 * n_target // n_tf)
    rng = common.rng(label)
    while True:
        tf = rng.permutation(slots).reshape(n_target, 2)
        if (tf[:, 0] != tf[:, 1]).all():
            return Graph(int(n_tf), np.sort(tf, axis=1))


def draw_effects(graph: Graph, effects=EFFECTS, label: str = CLASS_STREAM) -> np.ndarray:
    """The design effect of every edge of cell B, array (n_edges,): 0 for a null edge, otherwise its scale-O
    delta_1.  The targets with a non-null edge are the first of a random permutation of the targets (the first 20
    at 0.15, the next 40 at 0.05), and each takes one of its two edges at random: no target holds two."""
    n = sum(count for _, count in effects)
    if n > graph.n_target:
        raise ValueError("more non-null edges than targets")
    rng = common.rng(label)
    targets = rng.permutation(graph.n_target)[:n]
    which = rng.integers(0, 2, n)
    out = np.zeros(graph.n_edges)
    start = 0
    for delta, count in effects:
        out[2 * targets[start:start + count] + which[start:start + count]] = delta
        start += count
    return out


# ----------------------------------------------------------------------------
# The law of a unit
# ----------------------------------------------------------------------------


def target_noise(eps_tf: np.ndarray, residual: np.ndarray, beta_1, beta_2, tf: np.ndarray) -> np.ndarray:
    """Latent noise of the targets, (n_target, n_cells): beta_1 eps_a1 + beta_2 eps_a2 +
    sqrt(1 - beta_1^2 - beta_2^2) e_b.  ``eps_tf`` (n_tf, n_cells): noise of the TFs; ``residual`` (n_target,
    n_cells): e_b; ``beta_1``, ``beta_2``: coefficients of each target on its first and second TF, (n_target, 1)
    for one unit or (n_target, n_cells); ``tf`` (n_target, 2)."""
    return beta_1 * eps_tf[tf[:, 0]] + beta_2 * eps_tf[tf[:, 1]] + np.sqrt(1.0 - beta_1 ** 2 - beta_2 ** 2) * residual


@dataclass(frozen=True, eq=False)
class Params:
    """What :func:`draw` needs for a cell: per gene the log-mean ``m`` and the latent SD ``sigma``; the depth
    ``S`` with ``sd_lib`` and ``sd_eta``; ``tau_lat``; ``centre`` (K, n_edges), atanh of the coefficient of each
    state and edge before the donor effects; ``pair``, the detection pair of the genes; ``report``, the values that
    the table prints."""
    cell_id: str
    pair: str
    J: int
    nbar: float
    m: np.ndarray
    sigma: np.ndarray
    S: float
    sd_lib: float
    sd_eta: float
    tau_lat: float
    centre: np.ndarray
    report: dict = field(default_factory=dict)


def gene_values(calibration: C.Calibration, graph: Graph, pair: str) -> tuple[np.ndarray, np.ndarray]:
    """``(m, sigma)`` per gene: the TFs at the TF calibration and the targets at the target calibration of the
    detection pair (the calibrated sigma is kept at the high pair)."""
    n = (graph.n_tf, graph.n_target)
    m = np.repeat([calibration[f"m.{pair}.TF"], calibration[f"m.{pair}.target"]], n)
    return m, np.repeat([calibration["sigma.TF"], calibration["sigma.target"]], n)


def cell_params(cell, calibration: C.Calibration, graph: Graph, pair: str = "median", effect=None,
                latent=None) -> Params:
    """The parameters of cell A, or of cell B with the design ``effect`` of its edges and the solved state-1 beta
    of each effect size (``latent``: effect -> beta)."""
    tau = calibration.tau(cell.value("tau"), BETA0, "median")
    centre = np.full((K, graph.n_edges), ATANH0)
    for delta, beta in (latent or {}).items():
        centre[0, np.asarray(effect) == delta] = math.atanh(beta)
    m, sigma = gene_values(calibration, graph, pair)
    report = {"pair": pair, "d_a": calibration.get(f"pair.{pair}.TF"), "d_b": calibration.get(f"pair.{pair}.target"),
              "sigma_a": float(sigma[0]), "sigma_b": float(sigma[-1]), "m_a": float(m[0]), "m_b": float(m[-1]),
              "tau": tau["tau"], "tau_b": tau["tau_b"], "tau_lat": tau["tau_lat"]}
    return Params(cell.cell_id, pair, int(cell.value("J")), float(cell.value("nbar")), m, sigma, calibration["S"],
                  calibration["sd_lib"], calibration["sd_eta"], tau["tau_lat"], centre, report)


def draw(cell, r: int, p: Params, graph: Graph) -> G.Dataset:
    """The dataset of replicate ``r`` of an S4a cell, from the stream ``cell.label(r)`` (order of the draws: module
    docstring).  ``info`` holds, besides the entries of ``generator.draw``, ``beta_redraws`` (donor-state redraws
    under the bound, one per (unit, target) and round) and ``beta`` (units, edges), the coefficients of the units."""
    rng = common.rng(cell.label(r))
    n_genes, n_target, tf = graph.n_genes, graph.n_target, graph.tf
    n_pool = G.pool(p.J)
    member = np.zeros((n_pool, K), dtype=bool)
    for k in range(K):                                  # the J donors of state k
        member[rng.permutation(n_pool)[: p.J], k] = True
    donor, state = np.nonzero(member)                   # units sorted by donor, then state
    alpha = (G.SD_ALPHA * rng.standard_normal((n_pool, n_genes)))[donor]
    log_depth = math.log(p.S) + (p.sd_eta * rng.standard_normal(n_pool))[donor]
    b = rng.standard_normal((n_pool, n_target, 2))
    u = rng.standard_normal((n_pool, K, n_target, 2))
    n = G.unit_cells(p.nbar, rng.standard_normal((n_pool, K)))[donor, state]
    n_units = len(donor)
    centre = p.centre.reshape(K, n_target, 2)[state]    # (units, targets, 2)
    scale = p.tau_lat / G.SQRT2
    beta = np.tanh(centre + scale * (b[donor] + u[donor, state]))
    beta_redraws = 0
    over = (beta ** 2).sum(axis=2) >= BETA_BOUND
    for _ in range(G.MAX_REDRAWS):                      # the two u of a (unit, target) above the bound, again
        i, t = np.nonzero(over)
        if not len(i):
            break
        beta_redraws += len(i)
        beta[i, t] = np.tanh(centre[i, t] + scale * (b[donor[i], t] + rng.standard_normal((len(i), 2))))
        over[i, t] = (beta[i, t] ** 2).sum(axis=1) >= BETA_BOUND
    bounded = ~over.any(axis=1)                         # a unit with a target that never passes is absent
    beta[over] = 0.0
    level = p.m + alpha                                 # (units, genes): m_g + alpha_jg

    start = np.concatenate([[0], np.cumsum(n)])
    total = int(start[-1])
    counts, lib = np.empty((n_genes, total)), np.empty(total)
    min_nonzero, min_fraction = S.DETECTION["min_nonzero"], S.DETECTION["min_fraction"]

    def fill(idx: np.ndarray) -> np.ndarray:
        """Draw the cells of the units ``idx`` and return those in which a gene fails the detection rule."""
        ni = n[idx]
        off = np.concatenate([[0], np.cumsum(ni)])
        cell_unit = np.repeat(idx, ni)
        within = np.arange(off[-1]) - np.repeat(off[:-1], ni)
        where = slice(None) if len(idx) == n_units else start[cell_unit] + within
        logs = log_depth[cell_unit] + p.sd_lib * rng.standard_normal(off[-1])
        eps = rng.standard_normal((n_genes, off[-1]))   # rows of the TFs: their noise; rows of the targets: e_b
        bc = beta[cell_unit]                            # (cells, targets, 2)
        eps[graph.n_tf:] = target_noise(eps[:graph.n_tf], eps[graph.n_tf:], bc[:, :, 0].T, bc[:, :, 1].T, tf)
        y = rng.poisson(np.exp(logs + level[cell_unit].T + p.sigma[:, None] * eps))
        counts[:, where] = y
        lib[where] = y.sum(axis=0) + rng.poisson(np.exp(logs))
        nonzero = np.add.reduceat((y > 0).astype(np.int64), off[:-1], axis=1)
        passed = ((nonzero >= min_nonzero) & (nonzero >= min_fraction * ni)).all(axis=0)
        return idx[~passed]

    failed = fill(np.arange(n_units))
    redraws = 0
    for _ in range(G.MAX_REDRAWS):
        if not len(failed):
            break
        redraws += len(failed)
        failed = fill(failed)
    present = bounded.copy()
    present[failed] = False
    units = [G.Unit(donor=int(donor[i]), state=int(state[i]),
                    block=S.Block(counts=counts[:, start[i]:start[i + 1]], lib=lib[start[i]:start[i + 1]]))
             for i in np.flatnonzero(present)]
    gone = np.flatnonzero(~present)
    info = {"pool": n_pool, "redraws": int(redraws), "absent": int(len(gone)),
            "absent_units": tuple((int(donor[i]), int(state[i])) for i in gone), "beta_redraws": int(beta_redraws),
            "beta": beta[present].reshape(int(present.sum()), -1)}
    return G.Dataset(units=units, K=K, info=info)


# ----------------------------------------------------------------------------
# Truths: units on common random numbers, reachability, bisection
# ----------------------------------------------------------------------------


class TruthUnits:
    """The truth units of S4a on common random numbers: per donor one unit of ``n_cells`` cells of the S4a law, in
    which the edge of target 0 to its first TF carries the state's coefficient and every other edge has the centre
    atanh(0.3).  A unit gives two statistics: the z of the edge that carries the coefficient, and the z of its
    *sibling*, the edge of target 0 to its second TF.

    Every draw is made once per donor, in donor order, whatever the coefficient.  On the stream ``label``: the
    effects alpha of the two TFs of target 0 and of the target, eta, b of its two edges, their u followed by 1,000
    further pairs of u for the redraws, and per cell the depth noise, the noise of the two TFs, the residual of the
    target and three uniforms (the inverse-CDF Poisson draws of the first TF, of the target and of the rest of the
    library).  On the sub-stream ``label.library``: the other genes of the donor's unit (alpha; b, u and the redraws
    of the other targets; the noise of the other TFs and the residuals of the other targets).  The counts of every
    gene but the first TF and the target, and Z, are the rest of the library, one Poisson count of the summed mean.
    On the sub-stream ``label.sibling``: the count of the second TF of target 0, split off the rest of the library
    by a binomial draw with the share of its mean in the summed mean (so it is a Poisson count of its own mean,
    independent of what is left).  The rest and the count of the second TF do not depend on the coefficient; they
    are computed when a donor is first drawn and kept, while the draws of the stream ``label`` are made again at
    each pass.  Both z are deterministic functions of the state's coefficient: only the count of target 0 depends
    on it.  The redraw rule of the data applies: the u of the two edges of target 0 are replaced by the donor's next
    pair until beta_1^2 + beta_2^2 < 0.95, and a donor without such a pair has no unit (NaN).  The coefficient of
    the sibling is that of the accepted pair, which is how its z comes to depend on the state's coefficient.
    """

    def __init__(self, label: str, graph: Graph, m: np.ndarray, sigma: np.ndarray, S_: float, sd_lib: float,
                 sd_eta: float, tau_lat: float, n_cells: int = C.SIZES.truth_cells) -> None:
        self.label, self.graph, self.m, self.sigma = label, graph, np.asarray(m), np.asarray(sigma)
        self.S, self.sd_lib, self.sd_eta, self.tau_lat, self.n_cells = S_, sd_lib, sd_eta, tau_lat, int(n_cells)
        self.genes = (int(graph.tf[0, 0]), int(graph.tf[0, 1]), graph.n_tf)        # the two TFs and target 0
        self._library = common.rng(labels.sub(label, "library"))
        self._split = common.rng(labels.sub(label, "sibling"))
        self._rest: list[np.ndarray] = []
        self._second: list[np.ndarray] = []
        self._z: dict[float, tuple[list[float], list[float]]] = {}
        self._redrawn: dict[float, list[bool]] = {}

    def _donor(self, rng: np.random.Generator) -> dict:
        """The draws of one donor on the stream of the units."""
        n = self.n_cells
        alpha = G.SD_ALPHA * rng.standard_normal(3)
        eta = rng.standard_normal()
        b, u = rng.standard_normal(2), rng.standard_normal((1 + G.MAX_REDRAWS, 2))
        logs = math.log(self.S) + self.sd_eta * eta + self.sd_lib * rng.standard_normal(n)
        return {"alpha": alpha, "b": b, "u": u, "logs": logs, "eps": rng.standard_normal((3, n)),
                "uniform": rng.random((3, n))}

    def _rest_of_library(self, d: dict) -> tuple[np.ndarray, np.ndarray]:
        """``(rest, second)`` of a donor's unit: the rest of its library, from the sub-stream of the other genes
        (the counts of every gene but the first TF and the target of the edge, and Z), and the count of the second
        TF of target 0, which is part of it, from the sub-stream ``sibling`` (float32; counts below 2^24)."""
        g, rng, scale = self.graph, self._library, self.tau_lat / G.SQRT2
        a1, a2, row_b = self.genes
        alpha = G.SD_ALPHA * rng.standard_normal(g.n_genes)
        b, u = rng.standard_normal((g.n_target, 2)), rng.standard_normal((g.n_target, 2))
        beta = np.tanh(ATANH0 + scale * (b + u))
        for t in range(1, g.n_target):                  # the other targets: null, under the redraw rule
            while (beta[t] ** 2).sum() >= BETA_BOUND:
                beta[t] = np.tanh(ATANH0 + scale * (b[t] + rng.standard_normal(2)))
        eps = rng.standard_normal((g.n_genes, self.n_cells))
        eps[a1], eps[a2], alpha[a1], alpha[a2] = d["eps"][0], d["eps"][1], d["alpha"][0], d["alpha"][1]
        eps[g.n_tf + 1:] = target_noise(eps[:g.n_tf], eps[g.n_tf + 1:], beta[1:, :1], beta[1:, 1:], g.tf[1:])
        rate = np.exp((self.m + alpha)[:, None] + self.sigma[:, None] * eps)
        rate[[a1, row_b]] = 0.0                         # the two genes of the edge have their own draws
        total = 1.0 + rate.sum(axis=0)
        rest = G.poisson_ppf(d["uniform"][2], np.exp(d["logs"]) * total)
        second = self._split.binomial(rest.astype(np.int64), rate[a2] / total)
        return rest.astype(np.float32), second.astype(np.float32)

    def _unit(self, d: dict, ya: np.ndarray, second: np.ndarray, rest: np.ndarray, beta: float
              ) -> tuple[float, float, bool]:
        """z of the donor's unit at the state coefficient ``beta``, z of the sibling edge (the count ``second`` of
        the second TF with the same target count and library), and whether the u of the target were redrawn."""
        scale = self.tau_lat / G.SQRT2
        b1 = np.tanh(math.atanh(beta) + scale * (d["b"][0] + d["u"][:, 0]))
        b2 = np.tanh(ATANH0 + scale * (d["b"][1] + d["u"][:, 1]))
        ok = b1 * b1 + b2 * b2 < BETA_BOUND
        if not ok.any():
            return math.nan, math.nan, True
        c = int(np.argmax(ok))
        row_b = self.genes[2]
        eps_b = target_noise(d["eps"][:2], d["eps"][2:], b1[c], b2[c], np.array([[0, 1]]))[0]
        level = d["logs"] + self.m[row_b] + d["alpha"][2]
        yb = G.poisson_ppf(d["uniform"][1], np.exp(level + self.sigma[row_b] * eps_b))
        lib = ya + yb + rest
        return float(G.unit_z(ya, yb, lib)[0]), float(G.unit_z(second, yb, lib)[0]), c > 0

    def z(self, betas, n_donors: int, sibling: bool = False) -> dict:
        """``{beta: z}``: the scale-O z of the first ``n_donors`` donors' units at each state coefficient of
        ``betas``, arrays (n_donors,): of the edge that carries the coefficient or, with ``sibling``, of the other
        edge of its target.  The z already computed for a coefficient are kept."""
        keys = [float(x) for x in betas]
        have = {x: self._z.setdefault(x, ([], [])) for x in keys}
        first = min(len(v[0]) for v in have.values())
        if first < n_donors:
            rng = common.rng(self.label)
            a1 = self.genes[0]
            for i in range(n_donors):
                d = self._donor(rng)
                if i == len(self._rest):
                    rest, second = self._rest_of_library(d)
                    self._rest.append(rest)
                    self._second.append(second)
                if i < first:
                    continue
                ya = G.poisson_ppf(d["uniform"][0],
                                   np.exp(d["logs"] + self.m[a1] + d["alpha"][0] + self.sigma[a1] * d["eps"][0]))
                for x, (edge, other) in have.items():
                    if len(edge) == i:
                        value, beside, again = self._unit(d, ya, self._second[i], self._rest[i], x)
                        edge.append(value)
                        other.append(beside)
                        self._redrawn.setdefault(x, []).append(again)
        return {x: np.array(v[int(sibling)][:n_donors]) for x, v in have.items()}

    def redrawn(self, beta: float, n_donors: int) -> float:
        """Share of the first ``n_donors`` donors whose u were redrawn at the coefficient ``beta``."""
        self.z([beta], n_donors)
        return float(np.mean(self._redrawn[float(beta)][:n_donors]))


class Effect(NamedTuple):
    """The scale-O delta_1 of an edge (or of its sibling) at a state-1 coefficient of the edge: the mean over
    donors of z at ``beta`` minus z at 0.3 (the states 2 to 4 share one law), its Monte Carlo SE from the per-donor
    differences, the donors, whether the SE exceeds its bound at the largest number of donors, and the mean z of
    the null state with its SE."""
    beta: float
    delta: float
    se: float
    n_donors: int
    flagged: bool
    mu_null: float
    mu_null_se: float


def monte_carlo(units: TruthUnits, beta: float, sizes: C.Sizes = C.SIZES, n: int | None = None,
                sibling: bool = False) -> Effect:
    """delta_1 at the state-1 coefficient ``beta`` on the units of ``units``: of the edge that carries the
    coefficient or, with ``sibling``, of the other edge of its target on the same units.  ``n``: a fixed number of
    donors (a trial of a bisection); None applies the doubling rule of ``sim.cond_truth``."""
    donors = sizes.truth_donors if n is None else int(n)
    while True:
        z = units.z([BETA0, beta], donors, True) if sibling else units.z([BETA0, beta], donors)
        null = z[BETA0]
        diff = z[float(beta)] - null
        diff = diff[~np.isnan(diff)]
        se = float(diff.std(ddof=1) / math.sqrt(diff.size)) if diff.size > 1 else math.inf
        if n is not None or se <= sizes.truth_se or donors >= sizes.truth_donors_max:
            delta = float(diff.mean()) if diff.size else math.nan
            used = null[~np.isnan(null)]
            return Effect(float(beta), delta, se, donors, bool(se > sizes.truth_se), float(used.mean()),
                          float(used.std(ddof=1) / math.sqrt(used.size)))
        donors = min(2 * donors, sizes.truth_donors_max)


def bisect(units: TruthUnits, target: float, sizes: C.Sizes = C.SIZES) -> tuple[Effect, int]:
    """The state-1 coefficient at which the scale-O delta_1 equals ``target``, by ``truth.bisect_effect`` on
    [0.3, sqrt(0.95 - 0.3^2)]: a bisection at a fixed number of donors, the SE checked at its solution and, above
    its bound, the donors doubled and the bisection run again.  Returns the effect and the trials of the last
    bisection."""
    donors = sizes.truth_donors
    while True:
        def delta_1(x: float) -> float:
            return monte_carlo(units, BETA0 + x, sizes, n=donors).delta

        x, _, trials = TR.bisect_effect(delta_1, target, BETA_MAX - BETA0)
        res = monte_carlo(units, BETA0 + x, sizes, n=donors)
        if res.se <= sizes.truth_se or donors >= sizes.truth_donors_max:
            return res, trials
        donors = min(2 * donors, sizes.truth_donors_max)


def truth_units(calibration: C.Calibration, graph: Graph, pair: str, sizes: C.Sizes = C.SIZES,
                label: str | None = None) -> TruthUnits:
    """The truth units of cell B at a detection pair, on the truth stream of the cell."""
    m, sigma = gene_values(calibration, graph, pair)
    tau_lat = calibration.tau(D.cell(SCENARIO, "B").value("tau"), BETA0, "median")["tau_lat"]
    return TruthUnits(label or TR.stream(D.cell(SCENARIO, "B")), graph, m, sigma, calibration["S"],
                      calibration["sd_lib"], calibration["sd_eta"], tau_lat, sizes.truth_cells)


def solve(calibration: C.Calibration, graph: Graph, sizes: C.Sizes = C.SIZES, effects=EFFECTS) -> list[dict]:
    """The reachability check and the bisections of cell B, as rows of the calibration table.

    ``reach.s4a.B.max.<pair>`` (with ``.se``, ``.n_donors`` and ``.redrawn``, the share of truth donors redrawn
    under the bound): the scale-O delta_1 at the largest state-1 beta, at the median pair and, where an effect
    size exceeds it, at the high pair; per effect size ``reach.s4a.B.delta_1=<x>.high`` and ``.unreachable``;
    ``reach.s4a.B.high`` (every gene of both cells at the high pair) and ``reach.s4a.B.unreachable`` (cell B is
    not run); per effect size ``truth.s4a.B.delta_1=<x>.<beta, delta, se, n_donors, trials, redrawn>`` and
    ``truth.s4a.B.sibling_of_delta_1=<x>.<delta, se, n_donors>``, the true scale-O delta_1 of the other edge of the
    target of such an edge, on the units of the solved coefficient (at least its donors, doubled while its own SE
    exceeds the bound); and ``truth.s4a.B.<unreachable, n_donors, flagged, mu_null, mu_null.se>``.  These rows
    replace the rows of the same names that the calibration computes with the pair generator.
    """
    key = C.cell_key(D.cell(SCENARIO, "B"))
    label = TR.stream(D.cell(SCENARIO, "B"))
    targets = [float(delta) for delta, _ in effects]
    out, top, by_pair = [], {}, {}
    for pair in ("median", "high"):
        if pair == "high" and top["median"].delta >= max(targets):
            break
        by_pair[pair] = truth_units(calibration, graph, pair, sizes)
        top[pair] = res = monte_carlo(by_pair[pair], BETA_MAX, sizes)
        how = (f"stream {label}: scale-O delta_1 of an S4a unit at the largest state-1 beta ({BETA_MAX:.6g}), "
               f"{pair} pair")
        out += [C.row(f"reach.{key}.max.{pair}", res.delta, how),
                C.row(f"reach.{key}.max.{pair}.se", res.se, "its Monte Carlo SE"),
                C.row(f"reach.{key}.max.{pair}.n_donors", res.n_donors, "truth donors"),
                C.row(f"reach.{key}.max.{pair}.redrawn", by_pair[pair].redrawn(BETA_MAX, res.n_donors),
                      "share of the truth donors whose state-1 coefficients were redrawn under the bound")]
    high = {t: top["median"].delta < t for t in targets}
    lost = {t: high[t] and top["high"].delta < t for t in targets}
    for t in targets:
        name = f"reach.{key}.delta_1={labels.value_token(t)}"
        out += [C.row(f"{name}.high", high[t], "1 when the largest scale-O delta_1 at the median pair is below the "
                                               "effect size (S4a units)"),
                C.row(f"{name}.unreachable", lost[t], "1 when the effect size is not reached at the high pair "
                                                      "either (S4a units)")]
    out += [C.row(f"reach.{key}.high", any(high.values()), "1 when an effect size needs the high pair: every gene "
                                                           "of cells A and B then runs at it"),
            C.row(f"reach.{key}.unreachable", any(lost.values()), "1 when an effect size cannot be reached: the "
                                                                  "cell is not run")]
    out.append(C.row(f"truth.{key}.unreachable", any(lost.values()), "1 when an effect size cannot be reached"))
    if any(lost.values()):
        return out
    units = by_pair["high" if any(high.values()) else "median"]
    solved, beside = [], []
    for t in targets:
        res, trials = bisect(units, t, sizes)
        solved.append(res)
        sib = monte_carlo(units, res.beta, replace(sizes, truth_donors=res.n_donors), sibling=True)
        beside.append(sib)
        name = f"truth.{key}.delta_1={labels.value_token(t)}"
        out += [C.row(f"{name}.beta", res.beta, "state-1 coefficient of the edges of this effect size (bisection, "
                                               f"tolerance {TR.EFFECT_TOL} on the scale-O delta_1)"),
                C.row(f"{name}.delta", res.delta, "their true scale-O delta_1 (Monte Carlo)"),
                C.row(f"{name}.se", res.se, "its Monte Carlo SE"),
                C.row(f"{name}.n_donors", res.n_donors, "truth donors"),
                C.row(f"{name}.trials", trials, "evaluations of the last bisection"),
                C.row(f"{name}.redrawn", units.redrawn(res.beta, res.n_donors),
                      "share of the truth donors whose state-1 coefficients were redrawn under the bound")]
        name = f"truth.{key}.{SIBLING}delta_1={labels.value_token(t)}"
        out += [C.row(f"{name}.delta", sib.delta, "true scale-O delta_1 of the other edge of the target of an edge "
                                                  "of this effect size, on the same truth units (its centre is "
                                                  "atanh(0.3) in every state; the redraw rule selects its accepted "
                                                  "coefficients in state 1)"),
                C.row(f"{name}.se", sib.se, "its Monte Carlo SE"),
                C.row(f"{name}.n_donors", sib.n_donors, "truth donors")]
    last = max(solved, key=lambda x: x.n_donors)
    return out + [C.row(f"truth.{key}.n_donors", last.n_donors, "truth donors of the Monte Carlo run"),
                  C.row(f"truth.{key}.flagged", any(x.flagged for x in solved + beside),
                        "1 when a Monte Carlo SE exceeds its bound at the largest number of donors"),
                  C.row(f"truth.{key}.mu_null", last.mu_null, "mean scale-O z of a null edge of the cell"),
                  C.row(f"truth.{key}.mu_null.se", last.mu_null_se, "its Monte Carlo SE")]


# ----------------------------------------------------------------------------
# Context
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Context:
    """What the replicates and the tables of S4a need: the ``graph``; ``effect`` (n_edges,), the design effect of
    every edge of cell B; ``params`` (cell id -> :class:`Params`; a cell that is not run has none); ``delta`` and
    ``se`` (cell id -> arrays (n_edges, K)), the true scale-O contrasts and their Monte Carlo SEs (0 for the class
    ``null``, the solved value for an edge with an effect, the stored Monte Carlo value for its sibling);
    ``latent`` (effect size -> state-1 beta); ``unreachable`` (cell ids that are not run); ``rows``, the rows for
    the calibration table; ``values``, the same as a mapping."""
    graph: Graph
    effect: np.ndarray
    params: dict
    delta: dict
    se: dict
    latent: dict
    unreachable: tuple
    rows: list
    values: dict

    def effects(self, cell) -> np.ndarray:
        """The design effect of every edge in a cell: zeros in cell A."""
        return self.effect if cell.cell_id == "B" else np.zeros(self.graph.n_edges)

    def classes(self, cell) -> list[str]:
        """The class of every edge in a cell (:func:`class_token`)."""
        effect = self.effects(cell)
        return [class_token(x, y) for x, y in zip(effect, partner_effects(effect))]

    def zero(self, cell) -> np.ndarray:
        """True for the edges of the class ``null``, whose true contrasts are 0 by construction: neither edge of
        the target has a design effect, so the law of the edge is the same in every state."""
        effect = self.effects(cell)
        return (effect == 0) & (partner_effects(effect) == 0)


def inputs(calibration: C.Calibration, sizes: C.Sizes) -> dict:
    """The values on which the rows of :func:`solve` depend, under the names of the work file."""
    names = ["S", "sd_lib", "sd_eta", "sigma.TF", "sigma.target", "m.median.TF", "m.median.target", "m.high.TF",
             "m.high.target"]
    out = {f"s4a.input.{name}": calibration[name] for name in names}
    out["s4a.input.tau_lat"] = calibration.tau(D.cell(SCENARIO, "B").value("tau"), BETA0, "median")["tau_lat"]
    for name in ("truth_donors", "truth_donors_max", "truth_cells", "truth_se"):
        out[f"s4a.input.{name}"] = float(getattr(sizes, name))
    return out


def _complete(rows: list[dict]) -> bool:
    """True when stored rows hold what :func:`prepare` reads: the cell is recorded as unreachable, or every effect
    size has its solved coefficient and the true contrast of its sibling edges (rows written before the sibling
    classes existed lack the latter and are computed again)."""
    key = C.cell_key(D.cell(SCENARIO, "B"))
    values = {x["quantity"]: float(x["value"]) for x in rows}
    if f"reach.{key}.unreachable" not in values or f"reach.{key}.high" not in values:
        return False
    if values[f"reach.{key}.unreachable"]:
        return True
    tokens = [labels.value_token(float(delta)) for delta, _ in EFFECTS]
    return all(f"truth.{key}.{name}" in values for t in tokens
               for name in (f"delta_1={t}.beta", f"delta_1={t}.delta", f"delta_1={t}.se",
                            f"{SIBLING}delta_1={t}.delta", f"{SIBLING}delta_1={t}.se"))


def _stored(calibration: C.Calibration, root, sizes: C.Sizes) -> list[dict] | None:
    """The rows of :func:`solve` that the calibration table holds, or that an earlier call wrote under
    ``root/work`` from the same calibration values and sizes; None when there are none or they are not complete
    (:func:`_complete`)."""
    key = C.cell_key(D.cell(SCENARIO, "B"))
    if f"truth.{key}.unreachable" in calibration:
        q = calibration.rows["quantity"]
        rows = calibration.rows[q.str.startswith(f"reach.{key}.") | q.str.startswith(f"truth.{key}.")].to_dict(
            "records")
        if _complete(rows):
            return rows
    path = None if root is None else Path(root) / "work" / WORK_FILE
    if path is None or not path.is_file():
        return None
    table = C.read(path)
    want = inputs(calibration, sizes)
    if any(table.get(name) != value for name, value in want.items()):
        return None
    rows = table.rows[~table.rows["quantity"].isin(set(want))].to_dict("records")
    return rows if _complete(rows) else None


def _write(root, rows: list[dict], given: dict) -> Path:
    """Write the rows of :func:`solve` and the values they depend on under ``root/work`` (to a temporary name,
    then renamed)."""
    path = Path(root) / "work" / WORK_FILE
    tmp = path.with_name(f"_tmp.{os.getpid()}.{path.name}")
    table = C.Calibration(rows + [C.row(name, value, "value that the S4a truths were computed from")
                                  for name, value in given.items()])
    C.write(table, tmp)
    os.replace(tmp, path)
    return path


def prepare(calibration: C.Calibration, root=None, j_star=None, sizes: C.Sizes = C.SIZES) -> Context:
    """Everything that S4a computes once: the graph, the non-null edges of cell B, the reachability check of cell
    B with S4a units, the bisection of its two effect sizes and the true contrasts of their sibling edges
    (:func:`solve`), and the parameters and true contrasts of both cells.  When an effect size of cell B needs the
    high pair, every gene of both cells runs at it; when cell B cannot be reached, it is not run and cell A runs at
    the median pair.

    The true contrasts of cell B: (delta_1, -delta_1 / 3, -delta_1 / 3, -delta_1 / 3) with the solved delta_1 for
    an edge with a design effect, and with the stored delta_1 of the sibling class for the other edge of its
    target; 0 for the edges of the class ``null``.  In cell A every edge is of the class ``null``.

    The rows of :func:`solve` are read from the calibration table when it holds them complete (the solved effects
    and their sibling truths), otherwise from ``root/work/sim_cond_s4a_truth.csv`` when an earlier call wrote them
    from the same calibration values, and otherwise computed and written there.  ``j_star`` is not used (S4a does
    not need J_min).
    """
    graph = draw_graph()
    effect = draw_effects(graph)
    rows = _stored(calibration, root, sizes)
    if rows is None:
        rows = solve(calibration, graph, sizes)
        if root is not None:
            _write(root, rows, inputs(calibration, sizes))
    values = {x["quantity"]: float(x["value"]) for x in rows}
    a, b = D.cell(SCENARIO, "A"), D.cell(SCENARIO, "B")
    key = C.cell_key(b)
    unreachable = (b.cell_id,) if values[f"reach.{key}.unreachable"] else ()
    pair = "high" if values[f"reach.{key}.high"] and not unreachable else "median"
    params = {a.cell_id: cell_params(a, calibration, graph, pair)}
    zero = np.zeros((graph.n_edges, K))
    delta, se, latent = {a.cell_id: zero}, {a.cell_id: zero}, {}
    if not unreachable:
        contrast = np.concatenate([[1.0], np.full(K - 1, -1.0 / (K - 1))])
        delta[b.cell_id], se[b.cell_id] = zero.copy(), zero.copy()
        partner = partner_effects(effect)
        for target, _ in EFFECTS:
            token = labels.value_token(float(target))
            latent[target] = values[f"truth.{key}.delta_1={token}.beta"]
            for name, edges in ((f"truth.{key}.delta_1={token}", effect == target),
                                (f"truth.{key}.{SIBLING}delta_1={token}", (effect == 0) & (partner == target))):
                delta[b.cell_id][edges] = values[f"{name}.delta"] * contrast
                se[b.cell_id][edges] = values[f"{name}.se"] * np.abs(contrast)
        params[b.cell_id] = cell_params(b, calibration, graph, pair, effect, latent)
    return Context(graph, effect, params, delta, se, latent, unreachable, rows, values)


# ----------------------------------------------------------------------------
# Analysis of a replicate
# ----------------------------------------------------------------------------


def unit_values(units: R.Units, edges: np.ndarray) -> dict:
    """The scale-O values of every unit and edge, arrays (n_units, n_edges): ``z``, ``v``, ``eligible`` and
    ``flagged`` of ``unit.block_z``, all edges of a unit at once (the midranks of a gene are computed once and
    shared by its edges).  A unit enters an edge when it passes the block rules and both genes of the edge pass
    ``shared.block_gene_detection`` in it."""
    n_edges = len(edges)
    out = {"z": np.full((len(units), n_edges), np.nan), "v": np.full((len(units), n_edges), np.nan),
           "eligible": np.zeros((len(units), n_edges), dtype=bool),
           "flagged": np.zeros((len(units), n_edges), dtype=bool)}
    for i in np.flatnonzero(units.ok):
        block = units.units[i].block
        found = S.detected(block)
        bz = U.block_z(block, edges, (SCALE,), units.groups[i])[SCALE]
        out["z"][i], out["v"][i], out["flagged"][i] = bz.z, bz.v, bz.flagged
        out["eligible"][i] = bz.eligible & found[edges[:, 0]] & found[edges[:, 1]]
    return out


class Fitted(NamedTuple):
    """The stage-2 fits of the edges of a replicate: ``edges``, the indices of the edges that have a fit (at least
    two states with two donors each), ``fits`` (``stage2.ManyFits`` over these edges, in their order), ``donors``
    (K, n_edges), the donors of each state with a value, and ``n_values``, the unit-edge pairs with a value."""
    edges: np.ndarray
    fits: stage2.ManyFits
    donors: np.ndarray
    n_values: int


def stage2_edges(z: np.ndarray, v: np.ndarray, eligible: np.ndarray, donor: np.ndarray, state: np.ndarray,
                 n_states: int = K) -> Fitted:
    """The donor-state values of every edge and their fits by the compiled many-edge kernel.

    As ``replicate.stage2_scale`` for one edge: a unit has one label block and a donor one unit per state, so the
    unit statistic and the donor-state value are those of the block (both functions of the application are called
    all the same); a state enters the fit of an edge with at least two donors, and an edge is fitted with at least
    two such states."""
    zeta_r, v_r = U.unit_statistic(z[None], v[None], np.ones(1), eligible=eligible[None])
    zeta, var = U.donor_state_value(zeta_r[None], v_r[None])
    has = ~np.isnan(zeta)
    donors = np.zeros((n_states, zeta.shape[1]), dtype=np.int64)
    np.add.at(donors, state, has)
    enters = donors >= R.MIN_DONORS[SCALE]
    rows = has & enters[state] & (enters.sum(axis=0) >= 2)
    e, i = np.nonzero(rows.T)                           # rows sorted by edge, then by unit
    fitted = np.flatnonzero(rows.any(axis=0))
    ptr = np.concatenate([[0], np.cumsum(rows.sum(axis=0)[fitted])])
    fits = stage2.fit_many(zeta[i, e], var[i, e], state[i], donor[i], ptr)
    return Fitted(fitted, fits, donors, int(has.sum()))


def edge_records(fitted: Fitted, n_edges: int, classes: list[str], n_states: int = K) -> tuple[list[dict], dict]:
    """The record rows of the contrasts and of the omnibus of every edge, and the fields of the family row.

    A contrast row reads as ``replicate.contrast_record`` and an omnibus row as ``replicate.omnibus_record``.  When
    no edge failed, the family of the replicate is screened: ``call`` of a contrast row is its stage-2 call
    (``cond.screen_multiplicity``; missing outside the family), and the omnibus row of an edge holds ``selected``
    (stage 1), ``p_edge`` (its Bonferroni p-value) and ``call`` (the point-null family).  When the analysis of an
    edge failed, no family is screened and the family row carries the failure."""
    f, at = fitted.fits, fitted.edges
    shape = (n_edges, n_states)
    cols = {name: np.full(shape, np.nan) for name in ("estimate", "se", "df", "p", "lo", "hi", "p_treat", "mu",
                                                      "call")}
    e, k = at[f.edge], f.state
    for name, values in (("estimate", f.delta), ("se", f.se), ("df", f.df), ("p", f.p), ("lo", f.lo), ("hi", f.hi),
                         ("p_treat", f.p_treat), ("mu", f.mu)):
        cols[name][e, k] = values
    in_fit, testable = np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)
    in_fit[e, k], testable[e, k] = True, f.testable
    ok = np.zeros(n_edges, dtype=bool)
    ok[at] = f.ok
    code = np.zeros(n_edges, dtype=np.int64)
    code[at] = f.status
    om = {name: np.full(n_edges, np.nan) for name in ("p", "df", "selected", "p_edge", "call")}
    om["p"][at], om["df"][at] = f.p_omnibus, f.df2
    om_testable = np.zeros(n_edges, dtype=bool)
    om_testable[at] = f.omnibus_testable

    failed = int(f.failed.sum())
    family = {"n_fitted": int(len(at)), "n_failed_edges": failed}
    if failed:
        family["status"] = f"failed analysis of {failed} edges"
    else:
        index, ptr = f.family()
        screen = M.screen(f.p_treat[index], ptr)
        cols["call"][e[index], k[index]] = screen.calls
        two = np.flatnonzero(f.n_states == 2)           # two states: one test, and its call for both contrasts
        cols["call"][at[two], k[f.state_ptr[two] + 1]] = cols["call"][at[two], k[f.state_ptr[two]]]
        inside = ~np.isnan(screen.p_edge)
        om["selected"][at[inside]], om["p_edge"][at] = screen.selected[inside], screen.p_edge
        p_point = f.point_null_p()
        member = ~np.isnan(p_point)
        om["call"][at[member]] = M.point_null(p_point)[member]
        family |= {"status": DECIDED, "n_family": screen.n_family, "n_selected": screen.n_selected,
                   "level2": screen.level2, "n_calls": int(screen.calls.sum()), "n_point_family": int(member.sum()),
                   "n_point_calls": int(np.nansum(om["call"]))}

    out = []
    for edge in range(n_edges):
        base = {"edge": edge, "edge_class": classes[edge]}
        for state in range(n_states):
            rec = base | {"unit": f"edge {edge:03d} {R.state_unit(state)}", "kind": CONTRAST, "state": state + 1}
            if not in_fit[edge, state]:
                out.append(rec | {"status": UNTESTABLE, "testable": 0})
                continue
            if not ok[edge]:
                out.append(rec | {"status": f"failed fit: {stage2.STATUS[code[edge]]}"})
                continue
            rec |= {"estimate": cols["estimate"][edge, state], "se": cols["se"][edge, state],
                    "df": cols["df"][edge, state], "testable": int(testable[edge, state]),
                    "mu": cols["mu"][edge, state]}
            p = cols["p"][edge, state]
            exists = math.isfinite(p)
            if exists:
                rec |= {"decision": int(p < ALPHA), "p_value": p, "lo": cols["lo"][edge, state],
                        "hi": cols["hi"][edge, state], "p_treat": cols["p_treat"][edge, state]}
            if not math.isnan(cols["call"][edge, state]):
                rec["call"] = int(cols["call"][edge, state])
            rec["status"] = UNTESTABLE if not testable[edge, state] else DECIDED if exists else R.NO_STATISTIC
            out.append(rec)
        rec = base | {"unit": f"edge {edge:03d} {R.OMNIBUS}", "kind": OMNIBUS}
        if not in_fit[edge].any():
            out.append(rec | {"status": UNTESTABLE, "testable": 0})
            continue
        if not ok[edge]:
            out.append(rec | {"status": f"failed fit: {stage2.STATUS[code[edge]]}"})
            continue
        rec |= {"df": om["df"][edge], "testable": int(om_testable[edge])}
        exists = math.isfinite(om["p"][edge])
        if exists:
            rec |= {"decision": int(om["p"][edge] < ALPHA), "p_value": om["p"][edge]}
        rec |= {name: (om[name][edge] if name == "p_edge" else int(om[name][edge]))
                for name in ("selected", "p_edge", "call") if not math.isnan(om[name][edge])}
        rec["status"] = UNTESTABLE if not om_testable[edge] else DECIDED if exists else R.NO_OMNIBUS
        out.append(rec)
    return out, family


def analyse(cell, r: int, dataset: G.Dataset, graph: Graph, classes: list[str]) -> list[dict]:
    """The record rows of one replicate: the dataset, the units, per edge four contrasts and the omnibus, and the
    families.  The units are taken in the order of their donor and state and their jackknife allocations come from
    the stream ``jk`` of the replicate (``replicate.Units``); one allocation serves the 200 edges of a unit."""
    units = R.Units(cell, r, dataset)
    values = unit_values(units, graph.edges)
    fitted = stage2_edges(values["z"], values["v"], values["eligible"], units.donor, units.state, units.K)
    rows, family = edge_records(fitted, graph.n_edges, classes, units.K)
    base = {"method": METHOD, "scale": SCALE, "analysis": ""}
    tau2 = fitted.fits.tau2[fitted.fits.ok]
    head = [R.dataset_record(dataset) | {"beta_redraws": (dataset.info or {}).get("beta_redraws", math.nan)},
            base | {"unit": UNITS, "kind": UNITS, "status": DECIDED, "n_units": len(units),
                    "n_values": fitted.n_values, "n_flagged": int((values["flagged"] & values["eligible"]).sum()),
                    "tau2": float(tau2.mean()) if tau2.size else math.nan},
            base | {"unit": FAMILIES, "kind": FAMILIES} | family]
    return head + [base | row for row in rows]


def replicate(cell, r: int, context: Context) -> list[dict]:
    """Generate replicate ``r`` of an S4a cell and analyse it: the record rows of ``sagmb.sim.store``."""
    if cell.cell_id in context.unreachable:
        raise ValueError(f"the cell {C.cell_key(cell)} is recorded as unreachable and is not run")
    dataset = draw(cell, int(r), context.params[cell.cell_id], context.graph)
    return analyse(cell, int(r), dataset, context.graph, context.classes(cell))


# ----------------------------------------------------------------------------
# Summary rows
# ----------------------------------------------------------------------------


def _num(frame_: pd.DataFrame, column: str) -> np.ndarray:
    """A column as floats, NaN where missing or where the records have no such column."""
    if column not in frame_.columns:
        return np.full(len(frame_), np.nan)
    return pd.to_numeric(frame_[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def frame(rows: list[dict]) -> pd.DataFrame:
    """The S4a rows of ``sim_cond_power``: the columns of that table, then those that only S4a has."""
    unknown = sorted({k for row in rows for k in row} - set(COLUMNS))
    if unknown:
        raise ValueError(f"{TABLE} has no columns {unknown}")
    out = pd.DataFrame(rows, columns=COLUMNS)
    for c in INTEGERS:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").round().astype("Int64")
    return out


def pooled_row(sub: pd.DataFrame, column: str, row_class: str, kind: str, label: str) -> dict:
    """A rate pooled over the tests of each replicate (``shared.mc_interval``): the events of ``column`` over the
    decided tests of ``sub`` (one row per replicate and test), with the Korn-Graubard interval whose cluster is
    the replicate, the design effect and the replicate-bootstrap percentile interval on the stream ``label``, and
    the label of a rate of this ``kind``: the Bradley label of a size, with the wording of the row's class at the
    number of replicates with a decided test; no label for a power; and for a TREAT rate inside TREAT's interval
    null (:data:`INSIDE`) no label either, with that kind written in ``label_kind``, so that the row does not read
    as a power."""
    per = summary.replicate_counts(sub, by=[], decision=column).sort_values("replicate")
    x, m = per["x"].to_numpy(), per["m"].to_numpy()
    kg = intervals.korn_graubard(x, m)
    lo, hi = (kg.lower, kg.upper) if kg.has_interval else (math.nan, math.nan)
    out = {"R": int(len(per)), "n_decided": kg.clusters, "n_untestable": int(len(per)) - kg.clusters,
           "n_failed": int(per["n_failed"].sum()), "n_events": kg.events, "failures": "excluded", "n": kg.n_tests,
           "x": kg.events, "n_tests": kg.n_tests, "clusters": kg.clusters,
           "rate": math.nan if kg.rate is None else kg.rate, "lo": lo, "hi": hi,
           "design_effect": math.nan if kg.design_effect is None else kg.design_effect}
    if len(per):
        out["boot_lo"], out["boot_hi"] = summary.bootstrap_interval(np.column_stack([x, m]), summary.ratio_of_sums,
                                                                    label)
    if kind == T.SIZE:
        out |= {"label_kind": "Bradley",
                "label": summary.class_wording(summary.bradley_label(lo, hi), row_class, kg.clusters),
                "p_calibrated": summary.p_calibrated(kg.n_eff) if kg.n_eff else math.nan}
    else:
        out |= {"label_kind": INSIDE if kind == INSIDE else "", "label": ""}
    return out


def edge_spread(sub: pd.DataFrame, column: str) -> dict:
    """The smallest and the largest per-edge rate of ``column`` over the decided tests of each edge."""
    decided = sub[sub["status"] == DECIDED]
    if not len(decided):
        return {}
    rates = pd.to_numeric(decided[column]).groupby(decided["edge"].to_numpy()).mean()
    return {"edge_rate_min": float(rates.min()), "edge_rate_max": float(rates.max())}


def fdr_row(v: np.ndarray, d: np.ndarray, size: np.ndarray, all_null: bool, label: str) -> dict:
    """The realised FDR of a family over the decided replicates (``shared.mc_interval``): the mean of
    V / max(D, 1); where every hypothesis is null it is the FWER with its Clopper-Pearson interval, otherwise its
    interval is the replicate-bootstrap percentile interval.  ``size``: the hypotheses of the family."""
    if not len(v):
        return {}
    rate, lo, hi = summary.realised_fdr(v, d, all_null, label)
    return {"n": int(len(v)), "x": int(np.count_nonzero(v)), "n_events": int(np.count_nonzero(v)), "rate": rate,
            "lo": lo, "hi": hi, "label_kind": "FDR", "label": "", "fwer": float(np.mean(v > 0)),
            "calls_mean": float(np.mean(d)), "false_calls_mean": float(np.mean(v)), "family_mean": float(np.mean(size))}


def class_order(effect: np.ndarray) -> list[str]:
    """The classes of the edges with the design effects ``effect``, in the order of the table: ``null``, the
    sibling classes, the classes with an effect, each by increasing effect size."""
    pairs = sorted(set(zip(np.asarray(effect, dtype=float).tolist(), partner_effects(effect).tolist())))
    return [class_token(x, y) for x, y in pairs]


def summarise(cell, records: pd.DataFrame, context: Context) -> list[dict]:
    """The rows of an S4a cell in ``sim_cond_power`` from its replicate records.

    Per class of edges (``null``, the two sibling classes, delta_1 = 0.05, delta_1 = 0.15): the rejection rates of
    the state-1 contrast t, of TREAT and of the omnibus, pooled over the edges of the class and the replicates,
    next to the true delta_1 of the class.  The contrast t and the omnibus of the class ``null`` are sizes (the
    per-edge size of the null edges, with its Bradley label); in every other class the truth is not 0 and the rate
    carries no label.  The kind of a TREAT rate follows TREAT's own null: a class whose true delta_1 lies within
    the margin is inside it (label kind 'interval null', no Bradley label and no power), the class at 0.15 is a
    power.

    Per family (the meaningful calls and the stage-1 selections of the two-stage screen, the point-null family):
    the realised FDR, and in cell B the power on the hypotheses that are not null, pooled over them and the
    replicates, per class.  The truth flags come from the stored true contrasts and from the construction of the
    classes: a contrast is null when |delta| <= m; a stage-1 hypothesis is null when every contrast of the edge is
    (max_k |delta_ek| <= m over its four states); a point-null hypothesis is null only for an edge of the class
    ``null``, whose state means are equal by construction.  So a sibling edge is a true null of the two
    interval-null families while its true contrasts stay within the margin, and a false null of the point-null
    family: a call on it there is a discovery, not a false call."""
    row = cell.row(METHOD, SCALE)
    rec = records[records["replicate"] < row.n]
    kind = rec["kind"].astype(object) if "kind" in rec.columns else pd.Series("", index=rec.index)
    effects = context.effects(cell)
    classes = np.array(context.classes(cell), dtype=object)
    tokens = class_order(effects)
    zero_edge = context.zero(cell)
    delta, se = context.delta[cell.cell_id], context.se[cell.cell_id]
    par = context.params[cell.cell_id]
    ident = {"scenario": cell.scenario, "cell_id": cell.cell_id, "scale": SCALE, "class": row.cls, "role": ""}
    n_read = int(rec["replicate"].nunique())
    data = rec[rec["method"] == R.DATASET]
    shared = {k: v for k, v in par.report.items() if v is not None}
    shared |= {c: int(np.nansum(pd.to_numeric(data[c], errors="coerce"))) for c in ("redraws", "absent",
                                                                                    "beta_redraws")
               if c in data.columns}

    def of_class(frame_: pd.DataFrame, token: str) -> pd.DataFrame:
        return frame_[np.isin(frame_["edge"].to_numpy(dtype=float), np.flatnonzero(classes == token))]

    def truth(token: str) -> dict:
        edges = np.flatnonzero(classes == token)
        out = {"edge_class": token, "n_edges": int(len(edges)), "true_delta": float(delta[edges[0], 0]),
               "true_delta_se": float(se[edges[0], 0])}
        value = float(effects[edges[0]])
        if value in context.latent:                     # an edge with a design effect: its solved coefficient
            beta = context.latent[value]
            out |= {"rho_1": beta, "latent_delta": math.atanh(beta) - ATANH0}
        return out

    con = rec[kind == CONTRAST]
    first = con[pd.to_numeric(con["state"], errors="coerce") == 1] if len(con) else con
    first = first.assign(_treat=np.where(np.isfinite(_num(first, "p_treat")),
                                         (_num(first, "p_treat") < ALPHA).astype(float), np.nan))
    omn = rec[kind == OMNIBUS]
    out = []
    for token in tokens:
        edge = int(np.flatnonzero(classes == token)[0])
        at_zero = T.SIZE if zero_edge[edge] else T.POWER            # the truth is 0 by construction, or it is not
        treat = INSIDE if M.interval_null(delta[edge, 0]) else T.POWER
        for method, unit, sub, column, rate_kind in (
                ("M2-O contrast t", R.state_unit(0), of_class(first, token), "decision", at_zero),
                ("M2-O TREAT", R.state_unit(0), of_class(first, token), "_treat", treat),
                ("M2-O omnibus", R.OMNIBUS, of_class(omn, token), "decision", at_zero)):
            if not len(sub):
                continue
            tag = method.split()[-1]
            out.append(ident | {"method": method, "unit": unit} | truth(token)
                       | pooled_row(sub, column, row.cls, rate_kind, cell.mcboot(tag, token))
                       | edge_spread(sub, column))

    fam = rec[kind == FAMILIES].sort_values("replicate")
    decided = fam["replicate"].to_numpy()[(fam["status"] == DECIDED).to_numpy()]
    counts = {"R": n_read, "n_decided": int(len(fam)), "n_untestable": n_read - int(len(fam)),
              "n_failed": int(len(fam) - len(decided)), "failures": "excluded"}
    failed = set(fam["replicate"].to_numpy()[(fam["status"] != DECIDED).to_numpy()].tolist())
    null_contrast = M.interval_null(delta)                                  # (edges, states)
    null_edge = M.edge_null(null_contrast.ravel(), np.arange(0, delta.size + 1, delta.shape[1]))

    def per_replicate(frame_: pd.DataFrame, column: str, null: np.ndarray) -> tuple[np.ndarray, ...]:
        """V, D and the number of hypotheses of a family in each replicate whose families are decided."""
        call = _num(frame_, column)
        tab = pd.DataFrame({"replicate": frame_["replicate"].to_numpy(), "d": np.nan_to_num(call),
                            "v": np.nan_to_num(call) * null, "size": np.isfinite(call).astype(float)})
        tab = tab.groupby("replicate").sum().reindex(decided, fill_value=0.0)
        return tab["v"].to_numpy(), tab["d"].to_numpy(), tab["size"].to_numpy()

    def power(frame_: pd.DataFrame, column: str) -> pd.DataFrame:
        """The hypotheses of a family as tests of a pooled rate: decided where the hypothesis is in the family,
        failed in a replicate whose families failed, untestable elsewhere."""
        call = _num(frame_, column)
        other = np.where(frame_["replicate"].isin(failed).to_numpy(), "failed families", UNTESTABLE)
        return frame_.assign(_call=call, status=np.where(np.isfinite(call), DECIDED, other))

    edge_c = con["edge"].to_numpy(dtype=np.int64) if len(con) else np.zeros(0, dtype=np.int64)
    state_c = con["state"].to_numpy(dtype=np.int64) - 1 if len(con) else edge_c
    edge_o = omn["edge"].to_numpy(dtype=np.int64) if len(omn) else np.zeros(0, dtype=np.int64)
    families = (("M2-O screen: meaningful calls", "meaningful", con, "call", null_contrast[edge_c, state_c]),
                ("M2-O screen: stage-1 selections", "stage1", omn, "selected", null_edge[edge_o]),
                ("M2-O point-null family", "point_null", omn, "call", zero_edge[edge_o]))
    for method, tag, sub, column, null in families:
        v, d, size = per_replicate(sub, column, null)
        out.append(ident | {"method": method, "unit": "FDR", "edge_class": "all", "n_edges": int(len(effects))}
                   | counts | fdr_row(v, d, size, bool(null.all()), cell.mcboot("fdr", tag)))
        for token in tokens:
            alt = of_class(sub[~null], token)
            if len(alt):
                out.append(ident | {"method": method, "unit": "power"} | truth(token)
                           | pooled_row(power(alt, column), "_call", row.cls, T.POWER,
                                        cell.mcboot("power", tag, token)))
    return [x | {k: v for k, v in shared.items() if k not in x and k in COLUMNS} for x in out]


def tables(cells, root, context: Context) -> dict[str, pd.DataFrame]:
    """The rows of the S4a cells in ``sim_cond_power`` and an empty table of switch inputs (no rule reads S4a).

    ``root``: the folder of the C1 simulation outputs, a folder named ``cond``; the records of a cell are those of
    ``Store(root.parent, cell.stem)``.  A cell whose replicates are not all stored, and a cell that is not run, is
    left out and named in ``attrs['left_out']`` of the returned table."""
    rows, left_out = [], []
    for cell in cells:
        if cell.scenario != SCENARIO:
            continue
        if cell.cell_id in context.unreachable:
            left_out.append((cell.stem, 0, cell.R, "unreachable, not run"))
            continue
        records = Store(Path(root).parent, cell.stem)
        n = sum(1 for r in records.done() if r < cell.R)
        if n < cell.R:
            left_out.append((cell.stem, n, cell.R, "replicates not complete"))
            continue
        rows += summarise(cell, records.read(), context)
    out = frame(rows)
    out.attrs["left_out"] = left_out
    return {TABLE: out, "switch_inputs": T.frame(T.SWITCH, [])}
