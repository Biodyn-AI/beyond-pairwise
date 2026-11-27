"""The global-test design of the lead-lag simulation: the fixed graph, the parameter pools, the six cells, a dataset.

Keys followed:

* ``sim.leadlag_m10``: the geometry of the core with the core's ordering genes under this design's own law; the
  fixed graph (:func:`draw_graph`: 100 screened E2 targets of B_plasma drawn without replacement, every screened E2
  TF of each drawn target, all their pairs to the drawn targets) and its in-degree distribution against that of all
  screened E2 pairs (:func:`in_degree_table`); the pools (:func:`build`: 300 TF sets, 4,000 ordering-type sets,
  2,000 late sigmoids, the responder set of each (TF pool set, delta)); the six cells H0_null, H0_late, H0_select,
  H1_0.02, H1_0.05 and H1_0.10 (:func:`draw_plan`); a dataset of a cell and replicate (:func:`dataset`);
* ``sim.leadlag_dgp``: an ordering-type set copies (detection, R2_t) of an E_extra gene and takes an ordering-type
  shape, flat below R2_t 0.01; the joint calibration of (a, b); donor effects N(0, 0.3^2) per gene and donor;
  counts NB(mean lib exp(eta + gamma + coupling), size 5); a design 'reuses the core's ordering genes' and
  recomputes what they achieve under its own law (its own kappa);
* ``sim.leadlag_mechanisms``: a TF has eta_X = a_X + b_X phi_X(tau) + eps, eps ~ N(0, 0.3^2) per TF and cell; a
  responder at delay delta is the delayed target of its TF, eta_Y = a_Y + b_Y phi_X(tau - delta)
  + 0.5 exp(-delta / 0.02) eps, with the eps of that TF (phi_X takes its value at 0 below 0);
* ``sim.leadlag_truth``: the truth curve m*(u*) of every pool set at donor effect 0 under the design law, and its
  primary truth (the smoother at h = 0.05) on the lattice; a dataset looks its truth curves up by set index;
* ``sim.leadlag_streams``: ``sim.leadlag.m10.graph``, ``.tf_pool``, ``.pool``, ``.late``, ``.responders``, the
  dataset label ``sim.leadlag.m10.<cell>.rep<rrrr>`` and its suffixes ``.tfs``, ``.reg`` and ``.select``.

Simulated genes are roles.  A dataset has, in column order, the ordering genes (the core's), one TF gene per TF of
the graph, one target gene per drawn target and the pool genes; a real gene that is a TF of the graph and a drawn
target gives two simulated genes.  The pairs of the graph are index pairs (TF, target) into the TF and the target
block; they are the same in every cell and replicate.

Pools (calibrated once; kept with the design's parameter file through ``dgp.Params.more`` and ``.extra``):

* ``tf``: TF sets.  An increasing sigmoid or a pulse with probabilities 0.6 and 0.4, centre ~ U(0.20, 0.60), width
  or sd ~ U(0.05, 0.10) (``shapes.draw_m10_tf_shapes``); (detection, R2_t) copied together from a screened TF of
  the lineage drawn with replacement; calibrated with the fluctuation sd 0.3.
* ``pool``: ordering-type sets, the law of the ordering genes (flat sets included).
* ``late``: increasing sigmoids with centre ~ U(0.60, 0.90) and the ordering-type width; (detection, R2_t) copied
  from an E_extra gene drawn among those with R2_t >= 0.01, so that no late set is flat.
* ``resp_002``, ``resp_005``, ``resp_010``: for each delta the responder of every TF set, set k being calibrated
  against TF set k; (detection, R2_t) copied from a screened E2 target drawn with replacement, one draw per (TF
  set, delta).

Order of the draws.  Every function that draws takes a ``numpy.random.Generator``; :func:`build` and
:func:`dataset` build them from the labels of ``sagmb.sim.leadlag.design``:

* ``.graph``: ``rng.choice(n_target, size=100, replace=False)``, positions in the lineage's pool of screened E2
  targets; the drawn targets are then kept in increasing position;
* ``.tf_pool``: the 300 shapes (three uniforms each), then ``rng.integers(0, n_tf, 300)``;
* ``.pool``: ``rng.integers(0, n_extra, 4000)``, then the 4,000 ordering-type shapes (four uniforms each);
* ``.late``: ``rng.integers(0, n_eligible, 2000)`` (positions among the E_extra genes with R2_t >= 0.01, in pool
  order), then the 2,000 shapes (two uniforms each);
* ``.responders``: ``rng.integers(0, n_target, 300)`` for delta 0.02, then for 0.05, then for 0.10;
* ``<dataset>.tfs``: ``rng.integers(0, 300, A)``, the TF set of each TF of the graph;
* ``<dataset>.select`` (H0_select): ``rng.integers(0, 4000, 3000)``, the candidates;
* ``<dataset>.reg`` (H1 cells): ``rng.integers(0, in_degree)``, one draw per target: the position of its regulator
  among its TFs in increasing TF index;
* the dataset label: in H0_null ``rng.integers(0, 4000, 100)`` and in H0_late ``rng.integers(0, 2000, 100)`` (the
  target sets; nothing in the other cells); ``rng.integers(0, 4000, 2000)`` (the pool genes); the cells
  (``dgp.draw_cells``: n uniforms, n library normals); the donor effects (genes x donors, genes in column order);
  eps (TFs x cells); the counts gene after gene in column order.

A dataset is regenerated from its label and never written.
"""
from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass
from itertools import chain
from typing import Mapping

import numpy as np
import pandas as pd
import scipy.sparse as sp

from sagmb import common
from sagmb.sim.leadlag import design as dsg
from sagmb.sim.leadlag import dgp, expect, inputs, shapes, truth

DESIGN = "m10"
POOL_TF, POOL_GENES, POOL_LATE = "tf", "pool", "late"          # names of the pools in the parameter file
DELTAS = tuple(float(c.delta) for c in dsg.M10_CELLS if not c.null)             # 0.02, 0.05, 0.10
MECHANISM = {0.02: "M_del002", 0.05: "M_del005", 0.10: "M_del010"}              # the responder of each delta
GRAPH_ARRAYS = ("graph_targets", "graph_tfs", "graph_pair_tf", "graph_pair_target")
IN_DEGREE_COLUMNS = ("in_degree", "n_graph", "share_graph", "n_reference", "share_reference")


def responder_name(delta: float) -> str:
    """The name of the responder pool of a delay: ``resp_002``, ``resp_005``, ``resp_010``."""
    if float(delta) not in MECHANISM:
        raise KeyError(f"no responder pool at delta = {delta!r}")
    return f"resp_{round(float(delta) * 100):03d}"


@dataclass(frozen=True)
class Sizes:
    """The sizes of the design (``sim.leadlag_m10``); smaller values only in tests.  ``targets``: drawn targets of
    the graph; ``tf_sets``, ``pool_sets``, ``late_sets``: sets of the three pools (the responders have one set per
    TF set and delta); ``pool_genes``: non-target pool genes per dataset; ``candidates``: ordering-type candidates
    per dataset of H0_select."""
    targets: int = dsg.M10_TARGETS
    tf_sets: int = dsg.M10_TF_SETS
    pool_sets: int = dsg.M10_POOL_SETS
    late_sets: int = dsg.M10_LATE_SETS
    pool_genes: int = dsg.M10_POOL_GENES
    candidates: int = dsg.M10_SELECT_CANDIDATES

    def __post_init__(self):
        values = dataclasses.astuple(self)
        if any(int(v) != v or v < 1 for v in values) or self.candidates < self.targets:
            raise ValueError(f"sizes are positive integers with at least as many candidates as targets: {values}")

    def array(self) -> np.ndarray:
        return np.array(dataclasses.astuple(self), dtype=np.int64)


# ----------------------------------------------------------------------------
# The fixed graph
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Graph:
    """The graph of the design, fixed for all cells and replicates.

    ``targets`` (G,): the drawn targets, positions in the lineage's pool of screened E2 targets, increasing.
    ``tfs`` (A,): every TF with an E2 pair to a drawn target, positions in the lineage's pool of screened TFs,
    increasing.  ``pair_tf``, ``pair_target`` (J,): each pair as positions in ``tfs`` and in ``targets``, in the
    order of the lineage's E2 list (TF, then target).  A pair of the graph is every E2 pair with a drawn target,
    so the in-degree of a drawn target is its E2 in-degree.
    """
    targets: np.ndarray
    tfs: np.ndarray
    pair_tf: np.ndarray
    pair_target: np.ndarray

    def __post_init__(self):
        for name in ("targets", "tfs", "pair_tf", "pair_target"):
            a = np.array(getattr(self, name), dtype=np.int64)
            a.setflags(write=False)
            object.__setattr__(self, name, a)
        if self.pair_tf.shape != self.pair_target.shape or self.pair_tf.ndim != 1:
            raise ValueError("a pair is one TF position and one target position")

    @property
    def n_targets(self) -> int:
        return int(self.targets.size)

    @property
    def n_tfs(self) -> int:
        return int(self.tfs.size)

    @property
    def n_pairs(self) -> int:
        return int(self.pair_tf.size)

    @property
    def in_degree(self) -> np.ndarray:
        """(G,): the number of TFs of each target."""
        return np.bincount(self.pair_target, minlength=self.n_targets)

    @property
    def out_degree(self) -> np.ndarray:
        """(A,): the number of drawn targets of each TF."""
        return np.bincount(self.pair_tf, minlength=self.n_tfs)

    def regulators(self) -> tuple[np.ndarray, np.ndarray]:
        """(start, tf): the TFs of target g are ``tf[start[g]:start[g + 1]]``, in increasing TF position."""
        order = np.lexsort((self.pair_tf, self.pair_target))
        return np.concatenate([[0], np.cumsum(self.in_degree)]), self.pair_tf[order]

    def targets_of(self) -> tuple[np.ndarray, np.ndarray]:
        """(start, target): the targets of TF a are ``target[start[a]:start[a + 1]]``, in increasing position."""
        order = np.lexsort((self.pair_target, self.pair_tf))
        return np.concatenate([[0], np.cumsum(self.out_degree)]), self.pair_target[order]


def draw_graph(lin: inputs.Lineage, rng: np.random.Generator, n_targets: int = dsg.M10_TARGETS) -> Graph:
    """The graph of ``sim.leadlag_m10``: ``n_targets`` screened E2 targets of the lineage drawn without replacement
    (one call ``rng.choice(n_target, n_targets, replace=False)``), every screened E2 TF of each drawn target and
    all their pairs to the drawn targets."""
    if not 1 <= int(n_targets) <= lin.n_target:
        raise ValueError(f"{lin.lineage} has {lin.n_target} screened E2 targets: cannot draw {n_targets!r}")
    drawn = np.sort(rng.choice(lin.n_target, size=int(n_targets), replace=False))
    in_graph = np.isin(lin.e2_target, drawn)
    tfs = np.unique(lin.e2_tf[in_graph])
    return Graph(drawn, tfs, np.searchsorted(tfs, lin.e2_tf[in_graph]), np.searchsorted(drawn, lin.e2_target[in_graph]))


def in_degree_table(graph: Graph, lin: inputs.Lineage) -> pd.DataFrame:
    """The in-degree distribution of the simulated graph against that of all screened E2 pairs: one row per
    in-degree that occurs, with the number and the share of the drawn targets (``n_graph``, ``share_graph``) and of
    all screened E2 targets of the lineage (``n_reference``, ``share_reference``) that have it."""
    reference = np.bincount(lin.e2_target, minlength=lin.n_target)
    top = int(max(reference.max(initial=0), graph.in_degree.max(initial=0)))
    n_graph = np.bincount(graph.in_degree, minlength=top + 1)
    n_reference = np.bincount(reference, minlength=top + 1)
    k = np.flatnonzero((n_graph > 0) | (n_reference > 0))
    return pd.DataFrame({"in_degree": k, "n_graph": n_graph[k], "share_graph": n_graph[k] / graph.n_targets,
                         "n_reference": n_reference[k], "share_reference": n_reference[k] / lin.n_target},
                        columns=list(IN_DEGREE_COLUMNS))


def graph_summary(graph: Graph, lin: inputs.Lineage) -> dict:
    """Counts of the graph: targets, TFs, pairs, the real genes that are both a TF of the graph and a drawn target
    (two simulated genes each), and the mean, median and largest in-degree of the graph and of all screened E2
    targets."""
    reference = np.bincount(lin.e2_target, minlength=lin.n_target)
    both = set(np.asarray(lin.tf_ids, dtype=object)[graph.tfs]) & set(np.asarray(lin.target_ids, dtype=object)[
        graph.targets])
    out = {"n_targets": graph.n_targets, "n_tfs": graph.n_tfs, "n_pairs": graph.n_pairs, "n_both_roles": len(both),
           "max_out_degree": int(graph.out_degree.max(initial=0))}
    for name, deg in (("graph", graph.in_degree), ("reference", reference)):
        out.update({f"in_degree_mean_{name}": float(deg.mean()), f"in_degree_median_{name}": float(np.median(deg)),
                    f"in_degree_max_{name}": int(deg.max())})
    return out


# ----------------------------------------------------------------------------
# The pools and the design object
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class M10Design:
    """What a dataset of the design needs: the parameter sets, the graph, the sizes and the truth curves.

    ``params``: the parameter sets of the design ``m10`` (``dgp.Params``): the core's ordering genes under this
    design's law, the pools under ``more`` (``tf``, ``pool``, ``late``, ``resp_002``, ``resp_005``, ``resp_010``;
    each with its truth values at the 402 points) and the graph and sizes under ``extra``.  ``graph``, ``sizes``:
    read from them.  ``lattice``: pool name -> (2001, sets), the primary truth curve of every set (the smoother at
    h = 0.05 applied to its truth values).
    """
    params: dgp.Params
    graph: Graph
    sizes: Sizes
    lattice: Mapping[str, np.ndarray]

    @property
    def kappa(self) -> float:
        return self.params.kappa

    @property
    def n_ordering(self) -> int:
        return len(self.params.ordering)

    def pool(self, name: str) -> dgp.Pool:
        if name not in self.params.more:
            raise KeyError(f"the design {DESIGN} has no pool {name!r}")
        return self.params.more[name]

    @property
    def tf(self) -> dgp.Pool:
        """The TF sets."""
        return self.pool(POOL_TF)

    @property
    def genes(self) -> dgp.Pool:
        """The ordering-type sets (targets of H0_null and H0_select, pool genes of every cell)."""
        return self.pool(POOL_GENES)

    @property
    def late(self) -> dgp.Pool:
        """The late sigmoids (targets of H0_late)."""
        return self.pool(POOL_LATE)

    def responders(self, delta: float) -> dgp.Pool:
        """The responder sets of a delay: set k is the responder of TF set k."""
        return self.pool(responder_name(delta))

    def responder_genes(self, delta: float, tf_sets) -> shapes.Genes:
        """The responders of the TF sets ``tf_sets`` at a delay as genes on the delayed time: their log-rate at
        the time t is ``genes.eta(t - delta)`` = a_Y + b_Y phi_X(t - delta), without the coupling term."""
        k = np.asarray(tf_sets, dtype=np.int64)
        pool = self.responders(delta)
        return shapes.Genes(pool.a[k], pool.amp[k], self.tf.shape[k])


def _lineage(inp) -> inputs.Lineage:
    name = dsg.design(DESIGN).lineage
    lin = inp[name] if isinstance(inp, inputs.Inputs) else inp
    if not isinstance(lin, inputs.Lineage) or lin.lineage != name:
        raise ValueError(f"the design {DESIGN} needs the inputs of the lineage {name} with their arrays")
    return lin


def draw_tf_sets(lin: inputs.Lineage, rng: np.random.Generator, n: int) -> tuple[shapes.Shapes, np.ndarray]:
    """(shapes, source) of ``n`` TF sets: the shapes of ``sim.leadlag_m10``, then the screened TF of the lineage
    whose (detection, R2_t) each set copies."""
    shape = shapes.draw_m10_tf_shapes(rng, n)
    return shape, rng.integers(0, lin.n_tf, int(n))


def draw_gene_sets(lin: inputs.Lineage, rng: np.random.Generator, n: int) -> tuple[shapes.Shapes, np.ndarray]:
    """(shapes, source) of ``n`` ordering-type sets, as the ordering genes are drawn (``sim.leadlag_dgp``): the
    E_extra gene whose (detection, R2_t) each set copies, then an ordering-type shape."""
    source = rng.integers(0, lin.n_extra, int(n))
    return shapes.draw_ordering_shapes(rng, n), source


def late_eligible(lin: inputs.Lineage) -> np.ndarray:
    """Positions of the E_extra genes whose R2_t is at least 0.01: the genes a late set may copy."""
    return np.flatnonzero(lin.extra_r2 >= expect.R2_FLAT)


def draw_late_sets(lin: inputs.Lineage, rng: np.random.Generator, n: int) -> tuple[shapes.Shapes, np.ndarray]:
    """(shapes, source) of ``n`` late sets: the E_extra gene, drawn uniformly among those with R2_t >= 0.01, whose
    (detection, R2_t) each set copies, then an increasing sigmoid with centre ~ U(0.60, 0.90)."""
    eligible = late_eligible(lin)
    if eligible.size == 0:
        raise ValueError(f"{lin.lineage}: no E_extra gene has an R2_t of at least {expect.R2_FLAT}")
    source = eligible[rng.integers(0, eligible.size, int(n))]
    return shapes.draw_late_shapes(rng, n), source


def draw_responder_sources(lin: inputs.Lineage, rng: np.random.Generator, n: int) -> dict[float, np.ndarray]:
    """delta -> (n,): the screened E2 target whose (detection, R2_t) the responder of each TF set copies, drawn
    for delta = 0.02, then 0.05, then 0.10."""
    return {delta: rng.integers(0, lin.n_target, int(n)) for delta in DELTAS}


def build(inp, base: dgp.Params | None = None, sizes: Sizes = Sizes(), threads: int = 2) -> M10Design:
    """Draw and calibrate the design: the graph and the pools, with their truth curves.

    ``inp``: the inputs (``inputs.load()``, ``inputs.synthetic()``) or the lineage B_plasma.  ``base``: the
    parameter sets of the core, whose ordering genes the design uses (built when None).  The ordering genes are
    taken unchanged under this design's own kappa (stream ``sim.leadlag.m10.calib``); every pool is calibrated
    under the design law at donor effect 0 (``dgp.gene_pool``, ``dgp.target_pool``), on the streams of the module
    docstring.  ``Params.seconds`` of the result holds the wall time of each pool (``m10_*``).
    """
    lin = _lineage(inp)
    start = time.perf_counter()
    params = dgp.build_params(DESIGN, inp, base=base, threads=threads)
    lw = dgp.law(DESIGN, lin, params.kappa)
    graph = draw_graph(lin, common.rng(dsg.m10_stream("graph")), sizes.targets)
    seconds = {"m10_base": time.perf_counter() - start}

    def timed(name: str, fn):
        t0 = time.perf_counter()
        pool = fn()
        seconds[name] = time.perf_counter() - t0
        return pool

    shape, source = draw_tf_sets(lin, common.rng(dsg.m10_stream("tf_pool")), sizes.tf_sets)
    tf = timed("m10_tf", lambda: dgp.gene_pool(shape, lin.tf_detect[source], lin.tf_r2[source], lw, lw.focal,
                                               sd=shapes.SIGMA_EPS, source=source, threads=threads))
    shape, source = draw_gene_sets(lin, common.rng(dsg.m10_stream("pool")), sizes.pool_sets)
    genes = timed("m10_pool", lambda: dgp.gene_pool(shape, lin.extra_detect[source], lin.extra_r2[source], lw,
                                                    lw.tau, source=source, threads=threads))
    shape, source = draw_late_sets(lin, common.rng(dsg.m10_stream("late")), sizes.late_sets)
    late = timed("m10_late", lambda: dgp.gene_pool(shape, lin.extra_detect[source], lin.extra_r2[source], lw,
                                                   lw.tau, source=source, threads=threads))
    more = {POOL_TF: tf, POOL_GENES: genes, POOL_LATE: late}
    t0 = time.perf_counter()
    for delta, source in draw_responder_sources(lin, common.rng(dsg.m10_stream("responders")), sizes.tf_sets).items():
        more[responder_name(delta)] = dgp.target_pool(MECHANISM[delta], tf, lin.target_detect[source],
                                                      lin.target_r2[source], lw, source=source, threads=threads)
    seconds["m10_responders"] = time.perf_counter() - t0
    seconds["m10_total"] = time.perf_counter() - start
    extra = {"sizes": sizes.array(), "graph_targets": graph.targets, "graph_tfs": graph.tfs,
             "graph_pair_tf": graph.pair_tf, "graph_pair_target": graph.pair_target}
    return from_params(dataclasses.replace(params, more=more, extra=extra, seconds={**params.seconds, **seconds}))


def from_params(params: dgp.Params) -> M10Design:
    """The design object of parameter sets built by :func:`build` (or read by ``dgp.load``): the graph and the
    sizes from ``params.extra`` and the primary truth curve of every pool set on the lattice (computed here from
    the stored truth values; about 0.1 GB at the sizes of the key)."""
    names = (POOL_TF, POOL_GENES, POOL_LATE) + tuple(responder_name(x) for x in DELTAS)
    missing = [x for x in names if x not in params.more] + [x for x in ("sizes",) + GRAPH_ARRAYS
                                                            if x not in params.extra]
    if params.design != DESIGN or missing:
        raise ValueError(f"not the parameter sets of the design {DESIGN} with its pools and graph"
                         + (f" (missing: {', '.join(missing)})" if missing else ""))
    sizes = Sizes(*(int(v) for v in params.extra["sizes"]))
    graph = Graph(*(params.extra[x] for x in GRAPH_ARRAYS))
    lattice = {}
    for name in names:
        pool = params.more[name]
        if pool.truth is None:
            raise ValueError(f"the pool {name!r} holds no truth curve")
        curve = truth.primary_curve(pool.truth, dsg.H)
        curve.setflags(write=False)
        lattice[name] = curve
    return M10Design(params, graph, sizes, lattice)


def save(des: M10Design, root):
    """Write the design to ``<root>/params/m10.npz`` with the record of its calibration beside it
    (``dgp.save``); returns the path."""
    return dgp.save(des.params, root)


def load(root) -> M10Design:
    """The design from ``<root>/params/m10.npz``."""
    return from_params(dgp.load(root, DESIGN))


# ----------------------------------------------------------------------------
# The cells: the sets of a replicate
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Plan:
    """The parameter sets of one dataset.

    ``cell``: the stored name of its cell; ``label``: the dataset label.  ``tf_set`` (A,): the TF set of each TF
    of the graph.  ``target_pool``: the pool that ``target_set`` (G,) indexes: 'pool' (H0_null, H0_select), 'late'
    (H0_late) or the responder pool of the cell's delay, where the set of a target is the TF set of its
    regulator.  ``regulator`` (G,): the position, in the TFs of the graph, of the TF that each target responds to;
    -1 in a null cell.  ``pool_set`` (pool genes,): the ordering-type set of each pool gene.  ``delta``: the delay
    of the cell (None in a null cell).  ``candidates``: the candidate sets of H0_select in draw order, else None.
    """
    cell: str
    label: str
    tf_set: np.ndarray
    target_pool: str
    target_set: np.ndarray
    regulator: np.ndarray
    pool_set: np.ndarray
    delta: float | None = None
    candidates: np.ndarray | None = None


def select_targets(r2, n_targets: int) -> np.ndarray:
    """H0_select: the positions, in draw order, of the ``n_targets`` candidates of highest population R2 (``r2``
    holds the R2 of each candidate in draw order; equal values go to the earlier draw)."""
    r2 = np.asarray(r2, dtype=float)
    if r2.ndim != 1 or not 1 <= int(n_targets) <= r2.size:
        raise ValueError(f"cannot select {n_targets!r} of {r2.size} candidates")
    return np.sort(np.argsort(-r2, kind="stable")[: int(n_targets)])


def draw_plan(des: M10Design, cell, label: str, rng: np.random.Generator) -> Plan:
    """The parameter sets of a dataset of ``cell`` (a ``design.M10Cell`` or its name) with the dataset label
    ``label``; ``rng`` is the generator of that label, from which the target sets of H0_null and H0_late and the
    pool sets are drawn (in this order).  The TF sets come from ``<label>.tfs``, the candidates of H0_select from
    ``<label>.select`` and the regulators of an H1 cell from ``<label>.reg``.

    H0_select: the targets take, in draw order, the candidates of highest population R2 under the design law
    (``Pool.r2`` of their set).  H1 cells: each target responds to one of its TFs, chosen uniformly; its set is the
    responder, at the cell's delay, of that TF's set.
    """
    c = cell if isinstance(cell, dsg.M10Cell) else dsg.m10_cell(cell)
    streams = dsg.Streams(label)
    graph, sizes = des.graph, des.sizes
    tf_set = common.rng(streams.m10("tfs")).integers(0, len(des.tf), graph.n_tfs)
    regulator = np.full(graph.n_targets, -1, dtype=np.int64)
    candidates = None
    if c.targets == "ordering":
        name, target_set = POOL_GENES, rng.integers(0, len(des.genes), graph.n_targets)
    elif c.targets == "late":
        name, target_set = POOL_LATE, rng.integers(0, len(des.late), graph.n_targets)
    elif c.targets == "select":
        candidates = common.rng(streams.m10("select")).integers(0, len(des.genes), sizes.candidates)
        name, target_set = POOL_GENES, candidates[select_targets(des.genes.r2[candidates], graph.n_targets)]
    else:
        start, tfs = graph.regulators()
        regulator = tfs[start[:-1] + common.rng(streams.m10("reg")).integers(0, graph.in_degree)]
        name, target_set = responder_name(c.delta), tf_set[regulator]
    pool_set = rng.integers(0, len(des.genes), sizes.pool_genes)
    return Plan(c.name, label, tf_set, name, np.asarray(target_set, dtype=np.int64), regulator, pool_set,
                None if c.null else float(c.delta), candidates)


def plan_truth(des: M10Design, plan: Plan) -> np.ndarray:
    """The primary truth curves of the evaluated genes of a dataset, (2001, A + G + pool genes): the TFs, the
    targets and the pool genes in column order, each looked up by its set index."""
    return np.concatenate([des.lattice[POOL_TF][:, plan.tf_set], des.lattice[plan.target_pool][:, plan.target_set],
                           des.lattice[POOL_GENES][:, plan.pool_set]], axis=1)


# ----------------------------------------------------------------------------
# A dataset
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Dataset:
    """One dataset of the design.

    ``cell`` (stored name), ``r`` (None for a timing-only dataset), ``label``.  ``Y``: counts, cells x genes, CSR
    int32; columns: the ordering genes, the TFs of the graph, the targets, the pool genes.  ``roles`` (genes,):
    the codes ``dgp.ROLE_ORDERING``, ``ROLE_TF``, ``ROLE_TARGET``, ``ROLE_POOL``.  Cells, (n,) each: ``tau``,
    ``u_star``, ``donor`` (codes 0..``donors`` - 1), ``lib``, the pseudo-state masks ``root`` and ``terminal``.
    ``graph``: the pairs; ``plan``: the parameter sets.  ``gamma`` (genes, donors): the donor effects.  ``truth``
    (2001, evaluated genes): the primary truth curve of every evaluated gene (TFs, targets, pool genes).

    The evaluated genes are the columns after the ordering genes; ``pair_tf`` and ``pair_target`` give each pair
    as positions in that block (TF a at a, target g at A + g, pool gene k at A + G + k).
    """
    cell: str
    r: int | None
    label: str
    Y: sp.csr_matrix
    roles: np.ndarray
    tau: np.ndarray
    u_star: np.ndarray
    donor: np.ndarray
    donors: int
    lib: np.ndarray
    root: np.ndarray
    terminal: np.ndarray
    graph: Graph
    plan: Plan
    gamma: np.ndarray
    truth: np.ndarray

    @property
    def n(self) -> int:
        return self.Y.shape[0]

    @property
    def n_genes(self) -> int:
        return self.Y.shape[1]

    @property
    def n_ordering(self) -> int:
        return int((self.roles == dgp.ROLE_ORDERING).sum())

    @property
    def n_evaluated(self) -> int:
        return self.n_genes - self.n_ordering

    def columns(self, role: int) -> np.ndarray:
        """Columns of ``Y`` of the genes of a role."""
        return np.flatnonzero(self.roles == role)

    @property
    def evaluated_roles(self) -> np.ndarray:
        """(evaluated genes,): the role of every evaluated gene, in column order."""
        return self.roles[self.n_ordering:]

    @property
    def pair_tf(self) -> np.ndarray:
        """(J,): the position of each pair's TF among the evaluated genes."""
        return self.graph.pair_tf

    @property
    def pair_target(self) -> np.ndarray:
        """(J,): the position of each pair's target among the evaluated genes."""
        return self.graph.n_tfs + self.graph.pair_target


def gene_roles(n_ordering: int, graph: Graph, n_pool: int) -> np.ndarray:
    """(genes,) int8: the role of every column of a dataset: ordering genes, TFs, targets, pool genes."""
    return np.repeat(np.array([dgp.ROLE_ORDERING, dgp.ROLE_TF, dgp.ROLE_TARGET, dgp.ROLE_POOL], dtype=np.int8),
                     [int(n_ordering), graph.n_tfs, graph.n_targets, int(n_pool)])


def generate(des: M10Design, plan: Plan, cells: dgp.Cells, rng: np.random.Generator, *,
             donor_sd: float = shapes.SIGMA_DONOR, r: int | None = None) -> Dataset:
    """The counts of a dataset on given cells, with the parameter sets of ``plan``.

    Draws, in this order: the donor effects gamma ~ N(0, ``donor_sd``^2), (genes, donors), genes in column order;
    eps ~ N(0, 0.3^2), (TFs, cells); the counts (``dgp.nb_counts``), gene after gene in column order.  Log-rates:
    an ordering gene, a target of a null cell and a pool gene a + b phi(tau) + gamma; a TF the same + eps; a
    responder a_Y + b_Y phi_X(tau - delta) + gamma + 0.5 exp(-delta / 0.02) eps of its regulator.
    """
    graph = des.graph
    n_o, A, G = des.n_ordering, graph.n_tfs, graph.n_targets
    roles = gene_roles(n_o, graph, plan.pool_set.size)
    gamma = float(donor_sd) * rng.standard_normal((roles.size, cells.donors))
    eps = shapes.SIGMA_EPS * rng.standard_normal((A, cells.n))
    tau, donor = cells.tau, cells.donor
    t0, p0 = n_o + A, n_o + A + G
    if plan.delta is None:
        targets = dgp.eta_blocks(des.pool(plan.target_pool).genes[plan.target_set], tau, donor, gamma[t0:p0])
    else:
        targets = dgp.eta_blocks(des.responder_genes(plan.delta, plan.target_set), tau - plan.delta, donor,
                                 gamma[t0:p0], shapes.coupling(plan.delta) * eps[plan.regulator])
    blocks = chain(dgp.eta_blocks(des.params.ordering.genes, tau, donor, gamma[:n_o]),
                   dgp.eta_blocks(des.tf.genes[plan.tf_set], tau, donor, gamma[n_o:t0], eps),
                   targets,
                   dgp.eta_blocks(des.genes.genes[plan.pool_set], tau, donor, gamma[p0:]))
    Y = dgp.nb_counts(rng, blocks, cells.lib)
    return Dataset(plan.cell, r, plan.label, Y, roles, cells.tau, cells.u_star, cells.donor, cells.donors, cells.lib,
                   cells.root, cells.terminal, graph, plan, gamma, plan_truth(des, plan))


def dataset(des: M10Design, cell, r: int | None, inp, *, label: str | None = None, n: int | None = None) -> Dataset:
    """The dataset of replicate ``r`` of a cell of the design, generated from its labels (nothing is written).

    ``cell``: a ``design.M10Cell`` or its name (stored or of the keys).  The generator of the dataset label
    ``sim.leadlag.m10.<cell>.rep<rrrr>`` gives the target sets (H0_null, H0_late) and the pool sets
    (:func:`draw_plan`), then the cells (``dgp.draw_cells``: the geometry of the core at this design's kappa),
    then the donor effects, eps and the counts (:func:`generate`).  ``label`` replaces the dataset label (a
    timing-only dataset: ``design.timing_label('m10', 0, cell)``; ``r`` may then be None); ``n`` the number of
    cells (tests).
    """
    c = cell if isinstance(cell, dsg.M10Cell) else dsg.m10_cell(cell)
    lin = _lineage(inp)
    if label is None:
        label = dsg.dataset_label(DESIGN, r, c.name)
    rng = common.rng(label)
    plan = draw_plan(des, c, label, rng)
    cells = dgp.draw_cells(DESIGN, lin, des.kappa, rng, n)
    return generate(des, plan, cells, rng, r=None if r is None else int(r))
