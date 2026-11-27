"""The lineage-mimic designs of the lead-lag simulation on one dataset, as record rows.

Designs: mimic_B_plasma, mimic_mono_macro and fullmimic_B_plasma, and the Tier 2 variants mimic_AT2_AT1 and
fullmimic_mono_macro.  :func:`prepare` loads (or builds and saves) the parameter sets of a design and computes the
truths of its focal pools once per process; :func:`analyse` generates replicate r from its labels, runs every
method row of the design on it and returns the rows of ``sagmb.sim.store`` (one row per replicate, method and
unit).  Nothing is summarised over datasets here.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``):

* ``sim.leadlag_mimic``: the designs, their 100 focal pairs, the first-100 rule, the per-replicate share of
  delay-0 pairs that pass the screen and the share whose TF has a landmark-class lattice curve, the share of focal
  TF centres inside the u range of the lineage's gap window.
* ``sim.leadlag_methods``, ``sim.leadlag_pseudotime_modes``, ``sim.leadlag_root``: per mode (oracle and gene-split;
  gene-split alone in a full-size design) the full-data ordering, the statistics of every focal pair at the three
  windows, the screen on the mode's own u, and the half-sample procedures on the dataset's donor halves, each half
  with its own ordering (its own DPT with the root jitter, or u* ranked again within the half): M7 with the
  reference t at D_Kish - 1 df and the comparator references, M8 for the pairs whose TF is of landmark class, M9
  for the pairs with two monotone genes, and M7c on the cell halves of a design that has them.  In the first 100
  datasets of a mimic design also M6 and M3 in each mode, and one two-group placebo ordering of the dataset, the
  order within each group drawn again in every half, on which M3 and M7 (M7c) run with donor-adjusted and with
  unadjusted curves.
* ``sim.leadlag_truth``: the oriented truth s_hat A* of an interval and of the test of the truth as a null, with
  s_hat the orientation of the dataset's own full-data curves; theta_true = s_true A*; the sign error against
  both; the truth of the two-group placebo (0 for unadjusted curves; theta_P of the mean, over 100 within-group
  reorderings, of the curves of the cell expectations for donor-adjusted curves).
* ``leadlag.m7``, ``leadlag.theta_s``, ``leadlag.secondary_estimands`` (E3, E4), ``leadlag.half_samples``,
  ``leadlag.donor_rule``: through ``sagmb.leadlag.pipeline`` and ``sagmb.leadlag.halfsample``.  A pair with
  S' < 0.9 S is not estimable: its row is decided, it has no interval and it counts as not covered.
* ``leadlag.m7_calls_rule``, ``leadlag.theta_s_rule``, ``sim.leadlag_switch_inputs``: every row of a pair says
  whether the pair is in the delay-0 pool (a delay-0 mechanism and the screen passed) and in the landmark pool
  (also a TF of estimated landmark class in this replicate and mode), so that the counts x_r and m_r of a rule
  are sums over rows.
* ``leadlag.placebo_details`` (iii): theta_expected of the placebo, theta_P of the mean curves of the observed
  values over the same 100 reorderings, next to the truth.
* ``sim.leadlag_metrics``: the quantities of its list that a mimic table reads are columns of these rows
  (:data:`PAIR_COLUMNS` and the tuples after it; the dataset row of each mode holds the design diagnostics).
* ``sim.leadlag_streams``: the labels of ``sagmb.sim.leadlag.design``: the dataset label and its suffixes
  ``.halves``, ``.cellhalves``, ``.half_root.<kind>.h<iii>``, ``.two_group``, ``.two_group.<kind>.h<iii>``,
  ``.two_group_expected``, ``.M3``, ``.M6`` and ``.two_group.M3``.  The donor and cell halves of a dataset serve
  both modes and the placebo; each mode and each curve variant of a method starts a new generator from the one
  label of the method.

Rows.  ``method`` is M7, M7c, M8, M9, M6, M3 or ``dataset``; ``unit`` is ``<mode>.p<iii>.<window token>`` for a
pair at a window (``<mode>.p<iii>`` for M9, which has no window; ``two-group.<curves>.p<iii>.<window token>`` on
the placebo) and the mode for a ``dataset`` row.  The modes are written ``oracle``, ``gene-split`` and
``two-group``.  ``estimate``, ``se``, ``df``, ``p_value`` and ``decision`` are those of the reference of the
method (t at D_Kish - 1 df) for the null 0; the comparator references of M7 are columns with the suffix
``_<reference>``.  ``truth`` is the truth with its own orientation (s_true A*) and ``truth_oriented`` the value
that intervals and the test of the truth are judged against (s_hat A*).  A flag is 0 or 1, and missing where it
does not apply.  Status: ``decided`` for a row with a finite full-data estimate (also for a pair that is not
estimable), ``not finite`` for a row without one, and ``failed: ordering`` or ``failed: <ErrorName>`` for every
planned row of a run whose full-data ordering or curves failed, with the reason in ``note``.  A half whose own
ordering fails stays among the S halves as an undefined half and nothing is raised for it.  The pseudo-state
labels of a mode, and on the placebo also its orderings and its truths, are under the same guard: when one of them
raises for the data, the planned rows of that mode (of the placebo: of both curve variants) carry the failure and
the rows of the other modes are kept.

Cost on two threads is dominated by the DPT of the halves (``sagmb.leadlag.pipeline``): 0.5 to 0.7 s per half of
a dataset of 7,900 cells and 2.5 to 3.2 s per half at 31,779 cells; everything else is a few seconds.
"""
from __future__ import annotations

import math
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import scipy.sparse as sp
from scipy import stats

from sagmb import common
from sagmb.leadlag import curves as cv
from sagmb.leadlag import halfsample as hs
from sagmb.leadlag import naive
from sagmb.leadlag import pipeline as pl
from sagmb.sim.leadlag import design as dsg
from sagmb.sim.leadlag import dgp, inputs, truth
from sagmb.sim.store import DECIDED

ALPHA = hs.ALPHA
LEVELS = {"05": 0.05, "005": 0.005, "001": 0.001}      # levels of the test of the truth as a null
KINDS = ("mimic", "fullmimic")                         # kinds of design that this module analyses
DATASET = "dataset"                                    # method of the row of a dataset and mode
NOT_FINITE = "not finite"                              # status of a row without a finite full-data estimate
FAILED = "failed: "                                    # status of the planned rows of a run that failed
NO_ORDERING = FAILED + "ordering"                      # the mode has no ordering; the status of the DPT in 'note'
ALL, FIRST = "all", "first"                            # design_row: every dataset, or the first 100 only
ADJUSTED, UNADJUSTED = dsg.BOTH_CURVES
THETA_P, THETA_S, DELTA_HALF = "theta_P", "theta_S", "Delta_half"
REFERENCE = dsg.REFERENCES[0]                          # t at D_Kish - 1 df: the reference of M7, M8 and M9
COMPARATORS = dsg.REFERENCES[1:]                       # t at D - 1 df, the Satterthwaite df, the normal
DATA_ERRORS = (ArithmeticError, ValueError, RuntimeError)       # what a run raises for its own data

# Columns of the rows (the record layout).  Every row of a pair has PAIR_COLUMNS; RUN_COLUMNS when the full-data
# run of its mode gave curves; TRUTH_COLUMNS; then the columns of its method.
PAIR_COLUMNS = ("design", "design_row", "mode", "curves", "halves", "quantity", "bandwidth", "window", "pair",
                "cell", "mechanism", "profile", "slot", "tf_set", "delay0", "by_convention", "rates_are_sizes",
                "cls_x_true", "cls_y_true", "both_monotone_true")
RUN_COLUMNS = ("screened", "primary_set", "cls_x", "cls_y", "landmark", "both_monotone", "pool_delay0",
               "pool_landmark")
TRUTH_COLUMNS = ("a_star", "s_true", "s_hat", "s_differs", "truth", "truth_oriented", "truth_sec", "truth_defined")
TEST_COLUMNS = ("a_hat", "sign_error", "sign_error_oriented")
INFERENCE_COLUMNS = ("variance", "lower", "upper", "n_halves", "n_finite_halves", "estimable", "p_truth", "covers",
                     "not_covered") + tuple(f"reject_truth_{k}" for k in LEVELS) + TEST_COLUMNS
COMPARATOR_COLUMNS = tuple(f"{name}_{ref}" for ref in COMPARATORS
                           for name in ("df", "lower", "upper", "p_value", "decision", "p_truth", "not_covered"))
PEAK_COLUMNS = ("peak_lag", "at_boundary", "peak_lag_low", "peak_lag_high", "peak_lag_n", "peak_lag_true",
                "peak_lag_true_sec")
M6_COLUMNS = ("variance", "lower", "upper", "n_draws", "covers", "not_covered", "v_m7", "v_ratio") + TEST_COLUMNS
M3_COLUMNS = ("variance", "n_draws") + TEST_COLUMNS
EXPECTED_COLUMNS = ("a_expected", "theta_expected")
EXPECTED_TEST_COLUMNS = ("p_expected", "covers_expected", "not_covered_expected", "reject_expected_05")
HALF_SUMMARY = ("n_halves", "n_halves_failed", "n_auc_flagged", "n_state_flagged", "spearman_half_median",
                "spearman_half_min")                   # per kind of half, with the suffix _donor or _cell
DECILES = tuple(range(10, 100, 10))                    # of detection and of R2_t of the ordering genes


# ----------------------------------------------------------------------------
# What a process prepares once per design
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Context:
    """What the analysis of every dataset of a design shares: the ``design``, its ``lineage`` (the inputs of
    ``sagmb.sim.leadlag.inputs`` with their arrays), the parameter sets ``params`` of the design under its own
    law, and ``truths``, the truths of its focal pools at h = 0.05 and the three windows, by (profile, mechanism)
    and indexed by the set (``truth.pool_truths``).  ``B``: draws of M3 and of M6; ``n_reorder``: within-group
    reorderings of the expected two-group curves; ``seconds``: wall time of the steps of :func:`prepare`."""
    design: dsg.Design
    lineage: inputs.Lineage
    params: dgp.Params
    truths: Mapping[tuple[str, str], truth.PairTruth]
    root: Path
    B: int = dsg.B_NULL
    n_reorder: int = truth.N_REORDER
    seconds: Mapping[str, float] = field(default_factory=dict)


_CONTEXTS: dict[tuple, Context] = {}


def params_root(params_dir) -> Path:
    """The folder under which ``dgp.save`` keeps ``params/<design>.npz``: ``params_dir`` itself, or its parent
    when ``params_dir`` is the folder ``params``."""
    path = Path(params_dir)
    return path.parent if path.name == dgp.PARAMS_DIR else path


def design_params(design, inp, params_dir, *, n_sets: int = dsg.N_SETS, threads: int = 2) -> dgp.Params:
    """The parameter sets of a design: read from its file under ``params_dir`` when the file exists, otherwise
    built and saved (``dgp.build_params``, ``dgp.save``).  A design that takes the sets of another design (a
    full-size design takes those of the mimic design of its lineage) reads that design's file, or builds and
    saves it first, and evaluates the sets under its own law."""
    d = dsg.design(design)
    root = params_root(params_dir)
    if dgp.params_path(root, d).exists():
        return dgp.load(root, d)
    base = None
    if d.params != d.name:
        if dgp.params_path(root, d.params).exists():
            base = dgp.load(root, d.params)
        else:
            base = dgp.build_params(d.params, inp, n_sets=n_sets, threads=threads)
            dgp.save(base, root)
    params = dgp.build_params(d, inp, base=base, n_sets=n_sets, threads=threads)
    dgp.save(params, root)
    return params


def prepare(design, inp, params_dir, *, n_sets: int = dsg.N_SETS, B: int = dsg.B_NULL,
            n_reorder: int = truth.N_REORDER, threads: int = 2) -> Context:
    """The :class:`Context` of a mimic design, kept per process.

    ``design``: its name, or a ``design.Design`` (a ``dataclasses.replace`` copy with other ``n`` and ``n_rule =
    'fixed'``, or other ``halves``, gives a smaller dataset or fewer halves; the tests use it).  ``inp``: the
    inputs (``inputs.load()``, ``inputs.synthetic()``) or the design's lineage.  ``params_dir``: where the
    parameter files are (:func:`design_params`).  ``n_sets``: sets per focal pool when the sets are built here
    (50; smaller only in tests, and a replicate then takes its set indices modulo the pool size).  The truths of
    the pools are computed under the design's own law (``truth.pool_truths``; no r_res, which no mimic row
    estimates).
    """
    d = dsg.design(design)
    if d.kind not in KINDS:
        raise ValueError(f"{d.name} is not a mimic design")
    lin = inp[d.lineage] if isinstance(inp, inputs.Inputs) else inp
    root = params_root(params_dir)
    key = (d, id(lin), str(root), int(n_sets), int(B), int(n_reorder))
    if key in _CONTEXTS:
        return _CONTEXTS[key]
    t0 = time.perf_counter()
    params = design_params(d, lin, root, n_sets=n_sets, threads=threads)
    t1 = time.perf_counter()
    lw = dgp.law(d, lin, params.kappa)
    pools = {(p, m): truth.FocalSets(m, params.tf_pool(p).genes, t.a, t.amp, t.shape)
             for (p, m), t in params.target.items()}
    truths = truth.pool_truths(pools, truth.design_law(lw.focal, lw.library), bandwidths=(dsg.H,),
                               windows=dsg.WINDOWS, r_res=False, threads=threads)
    seconds = {"params": t1 - t0, "truths": time.perf_counter() - t1}
    _CONTEXTS[key] = Context(d, lin, params, truths, root, int(B), int(n_reorder), seconds)
    return _CONTEXTS[key]


# ----------------------------------------------------------------------------
# A dataset as the analysis reads it
# ----------------------------------------------------------------------------


def replicate_pairs(ctx: Context, r: int) -> tuple[dsg.Pair, ...]:
    """The pair layout of replicate ``r`` (``design.pairs``).  With pools of fewer than 50 sets (tests) a pair
    takes its set indices modulo the pool size."""
    pairs = dsg.pairs(ctx.design, r)
    n = int(ctx.params.n_sets)
    if n >= dsg.N_SETS:
        return pairs
    return tuple(replace(p, tf_set=p.tf_set % n, target_set=p.target_set % n) for p in pairs)


@dataclass(eq=False)
class Data:
    """One dataset as the analysis reads it.

    ``label``: the label its streams are built on; ``pairs``: its pair layout.  Cells, (n,) each: ``donor``
    (codes), ``lib``, ``u_star``, ``tau``, ``root`` and ``terminal`` (the pseudo-states).  ``x_order`` (n x
    ordering genes, CSR) with ``lib_order``: the ordering expression and its library.  ``X`` (n x focal genes,
    CSR): x = log1p(1e4 Y / lib) of the focal genes, the TF of pair i in column ``ix[i]`` and its target in
    ``iy[i]``.  ``x_genes`` (n x ordering genes, CSR): x of the ordering genes with the library ``lib`` of the
    analysis (the fidelity diagnostics).  ``truth``: the truths of the pairs, in their order.  ``eta`` (n x focal
    genes; None unless the placebo runs): the log-rate of each focal gene in each cell given the cell's latent
    draws; ``zero_prob``.
    """
    label: str
    pairs: tuple[dsg.Pair, ...]
    donor: np.ndarray
    lib: np.ndarray
    u_star: np.ndarray
    tau: np.ndarray
    root: np.ndarray
    terminal: np.ndarray
    x_order: sp.csr_matrix
    lib_order: np.ndarray
    X: sp.csr_matrix
    ix: np.ndarray
    iy: np.ndarray
    x_genes: sp.csr_matrix
    truth: truth.PairTruth
    n_ordering: int
    eta: np.ndarray | None = None
    zero_prob: float = 0.0

    @property
    def n(self) -> int:
        return int(self.donor.size)

    @property
    def streams(self) -> dsg.Streams:
        return dsg.Streams(self.label)


def load_dataset(ctx: Context, r: int, *, timing: bool = False, keep_rates: bool = False) -> Data:
    """Generate replicate ``r`` of the design from its labels (``dgp.dataset``) and keep what the analysis reads:
    the ordering expression of the ordering genes, x of the focal genes and the truths of its pairs; the counts
    are dropped.  ``timing``: a timing-only dataset, on the label ``<design>.timing<r>`` (never a replicate
    stream).  ``keep_rates``: keep the cell log-rates of the focal genes (the expected two-group curves)."""
    d = ctx.design
    label = dsg.timing_label(d, r) if timing else dsg.dataset_label(d, r)
    pairs = replicate_pairs(ctx, r)
    ds = dgp.dataset(d, r, ctx.params, ctx.lineage, pairs=pairs, label=label, keep_mean=keep_rates)
    n_o = ds.n_ordering
    counts = ds.Y[:, :n_o]
    x_order, lib_order = pl.ordering_expression(counts)
    X = pl.evaluation_expression(ds.Y[:, n_o:], ds.lib)
    eta = np.log(ds.focal_mean / ds.lib[:, None]) if keep_rates else None
    return Data(label=label, pairs=pairs, donor=ds.donor, lib=ds.lib, u_star=ds.u_star, tau=ds.tau, root=ds.root,
                terminal=ds.terminal, x_order=x_order, lib_order=lib_order, X=X,
                ix=np.array([p.tf_gene for p in pairs], dtype=np.int64),
                iy=np.array([p.target_gene for p in pairs], dtype=np.int64),
                x_genes=pl.evaluation_expression(counts, ds.lib), truth=truth.lookup(ctx.truths, pairs),
                n_ordering=int(n_o), eta=eta, zero_prob=float(ds.zero_prob))


def draw_halves(design: dsg.Design, donor, streams: dsg.Streams) -> dict[str, list[pl.Half]]:
    """The half-samples of a dataset by kind: S_sim balanced donor halves in complementary pairs (all distinct
    halves when fewer exist) from ``<dataset>.halves`` and, where the design has an M7c arm, its cell halves from
    ``<dataset>.cellhalves``.  The same halves serve every mode and the two-group placebo."""
    out = {}
    for kind, n_halves in design.halves:
        make = pl.donor_halves if kind == "donor" else pl.cell_halves
        out[kind] = make(donor, n_halves, common.rng(streams.halves(kind)))
    return out


class Guarded:
    """A source of orderings whose ``half`` never raises: when the run of a half raises for its own data, the
    half gets an ordering without a u whose status names the error, so that it stays among the S halves as an
    undefined half (``leadlag.m7``)."""

    def __init__(self, source, n_cells: int):
        self.source = source
        self.n_cells = int(n_cells)
        self.draws = bool(getattr(source, "draws", True))

    def full(self, rng: np.random.Generator | None = None) -> pl.Ordering:
        return self.source.full(rng)

    def half(self, half, rng: np.random.Generator | None = None) -> pl.Ordering:
        try:
            return self.source.half(half, rng)
        except DATA_ERRORS as err:
            return pl.Ordering(pl.DPT, np.full(self.n_cells, np.nan), np.asarray(half.cells, dtype=np.int64),
                               status=FAILED + type(err).__name__)


class _Kept:
    """A full-data ordering that exists, as a source (the placebo ordering serves both curve variants)."""

    def __init__(self, order: pl.Ordering):
        self.order = order

    def full(self, rng: np.random.Generator | None = None) -> pl.Ordering:
        return self.order


def mode_source(mode: str, data: Data) -> Guarded:
    """The orderings of a pseudotime mode on a dataset: u* ranked (oracle), or the DPT of the ordering genes
    with the pseudo-states of the dataset (gene-split)."""
    if mode == dsg.ORACLE:
        return Guarded(pl.OracleOrderings(data.u_star), data.n)
    if mode == dsg.GENE_SPLIT:
        return Guarded(pl.DPTOrderings(data.x_order, data.lib_order, data.root, data.terminal), data.n)
    raise ValueError(f"a mimic design has no mode {mode!r}")


# ----------------------------------------------------------------------------
# Columns
# ----------------------------------------------------------------------------


def _flags(values, defined=True) -> np.ndarray:
    """A 0/1 column as floats, NaN where it is not defined."""
    return np.where(defined, np.asarray(values, dtype=float), np.nan)


def sign_error(estimate, reference) -> np.ndarray:
    """1 where the estimate has the other sign than ``reference``, 0 where it has the same sign, NaN where either
    is 0 or missing.  The type-S rate of a test is the mean of this flag over its rejections of 0
    (``sim.leadlag_metrics``); a truth of exactly 0 has no type-S outcome."""
    est = np.asarray(estimate, dtype=float)
    ref = np.asarray(reference, dtype=float)
    with np.errstate(invalid="ignore"):
        return _flags(est * ref < 0, np.isfinite(est) & np.isfinite(ref) & (est != 0) & (ref != 0))


def sign_columns(estimate, value, truth_value, s_hat) -> dict[str, np.ndarray]:
    """``a_hat`` (the unoriented estimate s_hat x estimate; missing without an orientation), ``sign_error``
    against the truth with its own orientation and ``sign_error_oriented`` against ``value`` = s_hat A*."""
    est = np.asarray(estimate, dtype=float)
    return {"a_hat": est * np.asarray(s_hat, dtype=float), "sign_error": sign_error(est, truth_value),
            "sign_error_oriented": sign_error(est, value)}


def truth_columns(a_star, s_true, truth_value, truth_sec, s_hat) -> dict[str, np.ndarray]:
    """The truth of a statistic next to the orientation of the dataset (``sim.leadlag_truth``): ``a_star`` (A*,
    unoriented), ``s_true``, ``s_hat``, ``s_differs`` (s_hat is not s_true; NaN where either is missing),
    ``truth`` = s_true A*, ``truth_oriented`` = s_hat A*, the value that an interval of the procedure is judged
    against (0 where A* is 0, whatever s_hat), ``truth_sec`` (the secondary truth with its own orientation) and
    ``truth_defined``."""
    a_star, s_true, s_hat = (np.asarray(v, dtype=float) for v in (a_star, s_true, s_hat))
    value = np.where(a_star == 0, 0.0, s_hat * a_star)
    return {"a_star": a_star, "s_true": s_true, "s_hat": s_hat,
            "s_differs": _flags(s_hat != s_true, np.isfinite(s_hat) & np.isfinite(s_true)),
            "truth": np.asarray(truth_value, dtype=float), "truth_oriented": value,
            "truth_sec": np.asarray(truth_sec, dtype=float), "truth_defined": _flags(np.isfinite(value))}


def inference_columns(inf: hs.Inference, value, comparators: Sequence[str] = ()) -> dict[str, np.ndarray]:
    """The columns of a half-sample procedure (M7, M7c, M8 or M9) from its ``halfsample.Inference``.

    ``value``: the value the interval is judged against (the oriented truth s_hat A*; for Delta_half its truth),
    as it was passed to the inference.  Under the reference of the procedure: the estimate, V, sqrt(V), the df,
    the limits, the p-value of the null 0 and its decision at 0.05 (0 for a pair that is not estimable, which
    gets no call), S and S', the estimability flag, the p-value of the truth as a null, ``covers`` and
    ``not_covered`` (a pair that is not estimable is not covered) and the rejection of the truth at each level
    of ``LEVELS`` (0 for a pair that is not estimable).  Under each comparator reference: the df, the limits,
    the p-value and the decision for 0, the p-value of the truth and ``not_covered``.
    """
    est = inf.estimate
    finite = np.isfinite(est)
    judged = finite & np.isfinite(np.asarray(value, dtype=float))
    ref = inf.ref()
    cols = {"estimate": est, "se": inf.se, "df": np.full(est.shape, ref.df), "p_value": ref.p,
            "decision": _flags(ref.reject, finite), "variance": inf.variance, "lower": ref.lower,
            "upper": ref.upper, "n_halves": np.full(est.shape, float(inf.n_stored)),
            "n_finite_halves": inf.n_finite.astype(float), "estimable": _flags(inf.estimable, finite),
            "p_truth": ref.p_null, "covers": _flags(ref.covers, judged), "not_covered": _flags(~ref.covers, judged)}
    with np.errstate(invalid="ignore"):
        for token, level in LEVELS.items():
            cols[f"reject_truth_{token}"] = _flags(ref.p_null <= level, judged)
    for name in comparators:
        c = inf.ref(name)
        cols.update({f"df_{name}": np.full(est.shape, c.df), f"lower_{name}": c.lower, f"upper_{name}": c.upper,
                     f"p_value_{name}": c.p, f"decision_{name}": _flags(c.reject, finite),
                     f"p_truth_{name}": c.p_null, f"not_covered_{name}": _flags(~c.covers, judged)})
    return cols


def expected_columns(inf: hs.Inference) -> dict[str, np.ndarray]:
    """The test and the coverage of theta_expected by a half-sample procedure on the placebo, from an inference
    whose null value is theta_expected (``leadlag.placebo_details`` (iii)), under the reference of the
    procedure."""
    ref = inf.ref()
    judged = np.isfinite(inf.estimate) & np.isfinite(inf.null)
    with np.errstate(invalid="ignore"):
        return {"p_expected": ref.p_null, "covers_expected": _flags(ref.covers, judged),
                "not_covered_expected": _flags(~ref.covers, judged),
                "reject_expected_05": _flags(ref.p_null <= ALPHA, judged)}


def interval_columns(interval: naive.Interval, value) -> dict[str, np.ndarray]:
    """The columns of an M6 percentile interval: the estimate, V_M6 and its root, the limits, the draws, whether
    the interval leaves 0 out (``decision``), and ``covers`` and ``not_covered`` for ``value``."""
    est, lower, upper = interval.estimate, interval.lower, interval.upper
    ok = np.isfinite(est) & np.isfinite(lower) & np.isfinite(upper)
    judged = ok & np.isfinite(np.asarray(value, dtype=float))
    with np.errstate(invalid="ignore"):
        reject = ok & ((lower > 0) | (upper < 0))
        covers = (lower <= value) & (value <= upper)
        se = np.sqrt(interval.variance)
    return {"estimate": est, "se": se, "decision": _flags(reject, ok), "variance": interval.variance,
            "lower": lower, "upper": upper, "n_draws": interval.n_draws.astype(float),
            "covers": _flags(covers, judged), "not_covered": _flags(~covers, judged)}


def null_test_columns(test: naive.NullTest) -> dict[str, np.ndarray]:
    """The columns of an M3 test at one window: theta_P on the data, the two-sided p-value over the shuffles and
    its decision at 0.05, the variance and the number of the draws."""
    with np.errstate(invalid="ignore"):
        reject = test.p <= ALPHA
    return {"estimate": test.estimate, "p_value": test.p, "decision": _flags(reject, np.isfinite(test.p)),
            "variance": test.variance, "n_draws": test.n_draws.astype(float)}


def _windows(cols_by_window: Sequence[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Columns (pairs,) of each window stacked to (pairs, windows)."""
    return {k: np.stack([c[k] for c in cols_by_window], axis=-1) for k in cols_by_window[0]}


class _Rows:
    """The rows of one dataset and the wall time of its blocks."""

    def __init__(self, r: int):
        self.r = int(r)
        self.rows: list[dict] = []
        self.seconds: dict[str, float] = {}

    def add(self, method: str, unit: str, status: str, *columns: Mapping) -> None:
        row = {"replicate": self.r, "method": method, "unit": unit, "status": status}
        for part in columns:
            row.update(part)
        self.rows.append(row)

    @contextmanager
    def timed(self, block: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[block] = self.seconds.get(block, 0.0) + time.perf_counter() - start

    def pairs(self, method: str, prefix: str, base: Sequence[Mapping], fixed: Mapping, cols: Mapping[str, np.ndarray],
              windows: Sequence[float] | None, *, select=None, ok=None) -> None:
        """One row per pair (and window) of a method.  ``base``: the columns of each pair; ``fixed``: columns
        of every row; ``cols``: arrays (pairs, windows), or (pairs,) for a value without a window; ``select``: a
        mask of the pairs that have a row; ``ok``: a mask like the estimate, False where the row has no finite
        result (status ``not finite``; by default where the estimate is not finite)."""
        cols = {k: np.asarray(v) for k, v in cols.items()}
        if ok is None:
            ok = np.isfinite(cols["estimate"])
        lists = {k: v.tolist() for k, v in cols.items()}
        flat = {k: v.ndim == 1 for k, v in cols.items()}
        ok = np.asarray(ok).tolist()
        for i in (range(len(base)) if select is None else np.flatnonzero(select).tolist()):
            if windows is None:
                values = {k: lists[k][i] for k in lists}
                self.add(method, f"{prefix}.p{i:03d}", DECIDED if ok[i] else NOT_FINITE, base[i], fixed,
                         {"window": math.nan}, values)
                continue
            for w, lam in enumerate(windows):
                values = {k: (lists[k][i] if flat[k] else lists[k][i][w]) for k in lists}
                self.add(method, f"{prefix}.p{i:03d}.{dsg.window_token(lam)}", DECIDED if ok[i][w] else NOT_FINITE,
                         base[i], fixed, {"window": float(lam)}, values)

    def lost(self, method: str, prefix: str, base: Sequence[Mapping], fixed: Mapping, windows: Sequence[float],
             failure: tuple[str, str]) -> None:
        """The planned rows of a method on a run that failed: every pair at every window, with the failure
        ``(status, note)`` and no value."""
        status, note = failure
        for i in range(len(base)):
            for lam in windows:
                self.add(method, f"{prefix}.p{i:03d}.{dsg.window_token(lam)}", status, base[i], fixed,
                         {"window": float(lam), "note": note})


def pair_columns(ctx: Context, data: Data) -> list[dict]:
    """The columns of each pair that do not depend on the run: the design, the pair and its cell, whether its
    mechanism is one of the four delay-0 mechanisms, whether its theta truths are 0 by convention (M_flat) and
    whether its rates are sizes (never in a mimic design, where the truth curves of M_flat follow the library
    law), and the classes of its primary truth curves (codes of ``curves``: 1 monotone, 0 landmark, -1
    undefined)."""
    tr = data.truth
    k = tr.bandwidth_index(dsg.H)
    out = []
    for i, p in enumerate(data.pairs):
        out.append({"design": ctx.design.name, "pair": int(p.index), "cell": p.cell, "mechanism": p.mechanism,
                    "profile": p.profile, "slot": int(p.slot), "tf_set": int(p.tf_set),
                    "delay0": float(p.mechanism in dsg.DELAY0), "by_convention": float(tr.by_convention[i]),
                    "rates_are_sizes": float(tr.rates_are_sizes[i]), "cls_x_true": float(tr.cls_x[i, k]),
                    "cls_y_true": float(tr.cls_y[i, k]), "both_monotone_true": float(tr.both_monotone[i, k])})
    return out


def run_columns(base: Sequence[Mapping], mode: str, curves: str, full: pl.RunStats | None) -> list[dict]:
    """The columns of each pair on one run: the mode and the curve variant and, when the run gave curves, the
    screen outcome of the pair on the run's own u, whether it belongs to the primary pair set of the tables
    (screened, or an M_flat pair, which is always analysed), the estimated classes of its TF and target (codes of
    ``curves``), and its membership of the delay-0 pool (a delay-0 mechanism, screen passed) and of the landmark
    pool (also a TF of estimated landmark class), as ``leadlag.m7_calls_rule`` and ``leadlag.theta_s_rule``
    define them."""
    out = []
    for i, b in enumerate(base):
        row = dict(b, mode=mode, curves=curves, bandwidth=float(dsg.H))
        if full is not None:
            screened, landmark = bool(full.pair_screened[i]), bool(full.landmark[i])
            row.update({"screened": float(screened), "primary_set": float(screened or b["mechanism"] == dsg.FLAT),
                        "cls_x": float(full.cls[full.ix[i]]), "cls_y": float(full.cls[full.iy[i]]),
                        "landmark": float(landmark), "both_monotone": float(full.both_monotone[i]),
                        "pool_delay0": float(bool(b["delay0"]) and screened),
                        "pool_landmark": float(bool(b["delay0"]) and screened and landmark)})
        out.append(row)
    return out


def theta_truth(data: Data, s_hat: np.ndarray, statistic: str) -> dict[str, np.ndarray]:
    """:func:`truth_columns` of theta_P or theta_S of the dataset's pairs, arrays (pairs, windows): the primary
    truth at h = 0.05 with the orientation ``s_hat`` of the run."""
    tr = data.truth
    k = tr.bandwidth_index(dsg.H)
    if statistic == THETA_P:
        return truth_columns(tr.a_p[:, :, k], tr.s[:, :, k], tr.theta_p[:, :, k], tr.theta_p_sec, s_hat)
    return truth_columns(tr.a_s[:, :, k], tr.s[:, :, k], tr.theta_s[:, :, k], tr.theta_s_sec, s_hat)


def delta_truth(data: Data) -> dict[str, np.ndarray]:
    """The truth columns of Delta_half, arrays (pairs,): the value on the primary truth curves (it has no
    orientation, so ``truth_oriented`` = ``truth``) and the secondary value.  The truth has a meaning for the
    pairs with two monotone truth curves (``both_monotone_true``)."""
    tr = data.truth
    value = tr.delta_half[:, tr.bandwidth_index(dsg.H)]
    nan = np.full(value.shape, np.nan)
    return {"a_star": nan, "s_true": nan, "s_hat": nan, "s_differs": nan, "truth": value, "truth_oriented": value,
            "truth_sec": tr.delta_half_sec, "truth_defined": _flags(np.isfinite(value))}


# ----------------------------------------------------------------------------
# One pseudotime mode
# ----------------------------------------------------------------------------


def _attempt(block: str, fn: Callable):
    """``(fn(), None)``, or ``(None, (status, note))`` when ``fn`` raises for its own data: the status
    ``failed: <ErrorName>`` and the note ``<block>: <message>``."""
    try:
        return fn(), None
    except DATA_ERRORS as err:
        return None, (FAILED + type(err).__name__, f"{block}: {err}")


def full_run(source, data: Data, *, rng: np.random.Generator | None = None, adjust: bool = True
             ) -> tuple[pl.Ordering | None, pl.RunStats | None, tuple[str, str] | None]:
    """The full-data ordering of a source and the statistics of every pair on it: ``(ordering, statistics,
    failure)``, the failure None when both exist and ``(status, note)`` otherwise: ``failed: ordering`` with the
    status of the DPT run in the note when the run gave no ordering, ``failed: <ErrorName>`` when a step raised
    for its data."""
    order, failure = _attempt("ordering", lambda: source.full(rng))
    if order is None:
        return None, None, failure
    if not order.ok:
        return order, None, (NO_ORDERING, "ordering: " + (order.status if order.status != pl.OK else "too_few_cells"))
    full, failure = _attempt("curves", lambda: pl.run_statistics(order, data.donor, data.X, data.ix, data.iy,
                                                                 adjust=adjust, lams=dsg.WINDOWS))
    return order, full, failure


def half_summary(res: pl.M7Result | None, kind: str) -> dict[str, float]:
    """The columns of a dataset row on the halves of one kind: their number, the halves without an ordering or
    curves, the AUC-flagged and the state-flagged halves, and the median and the minimum over the halves of the
    Spearman correlation of the half's u with the full-data u."""
    if res is None:
        return {}
    rho = res.halves.table["spearman_full"].to_numpy(dtype=float)
    rho = rho[np.isfinite(rho)]
    values = (res.n_halves, res.n_failed, res.n_auc_flagged, res.n_state_flagged,
              float(np.median(rho)) if rho.size else math.nan, float(rho.min()) if rho.size else math.nan)
    return {f"{name}_{kind}": float(v) for name, v in zip(HALF_SUMMARY, values)}


def gap_share(ctx: Context, pairs: Sequence[dsg.Pair]) -> tuple[int, int]:
    """(focal TFs with a centre, those whose centre lies in the u range of the lineage's gap window): the TF
    sets of the dataset's pairs with a profile (an M_flat TF has no centre)."""
    centres = np.array([ctx.params.tf_pool(p.profile).shape.centre[p.tf_set] for p in pairs if p.profile])
    return int(centres.size), int(ctx.lineage.in_gap(centres).sum())


def _spearman(a, b) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    return float(stats.spearmanr(a[ok], b[ok])[0]) if ok.sum() >= 3 else math.nan


def ordering_gene_columns(data: Data, full: pl.RunStats) -> dict[str, float]:
    """Fidelity diagnostics on the ordering genes of a dataset (``sim.leadlag_metrics``): the deciles (10% to
    90%, linear interpolation) of their detection (share of the cells with a nonzero count) and of their R2_t
    along the run's u (x with the library of the analysis, donor-adjusted, h = 0.05) over the genes that have
    one, the number of those genes, and the share of the ordering genes that pass the screen."""
    q = np.array(DECILES) / 100.0
    n_nonzero = cv.n_nonzero(data.x_genes)
    cols = {f"ordering_detection_d{d}": float(v) for d, v in zip(DECILES, np.quantile(n_nonzero / data.n, q))}
    r2 = full.run.fit(data.x_genes).r2
    have = np.isfinite(r2)
    cols["ordering_n_r2t"] = float(have.sum())
    cols["ordering_screen_share"] = float(np.mean(cv.evaluable(n_nonzero, data.n, r2)))
    values = np.quantile(r2[have], q) if have.any() else np.full(q.size, np.nan)
    cols.update({f"ordering_r2t_d{d}": float(v) for d, v in zip(DECILES, values)})
    return cols


def dataset_columns(ctx: Context, data: Data, mode: str, order: pl.Ordering | None, full: pl.RunStats | None,
                    blocks: Mapping[str, pl.M7Result]) -> dict:
    """The columns of the row of a dataset and mode: the design diagnostics of ``sim.leadlag_metrics`` and
    ``sim.leadlag_mimic``."""
    d, lin = ctx.design, ctx.lineage
    n_centres, n_gap = gap_share(ctx, data.pairs)
    cols = {"design": d.name, "design_row": ALL, "mode": mode, "n_cells": float(data.n),
            "n_ordering_genes": float(data.n_ordering), "n_pairs": float(len(data.pairs)),
            "n_tf_centres": float(n_centres), "n_tf_centres_in_gap": float(n_gap),
            "share_tf_centres_in_gap": n_gap / n_centres if n_centres else math.nan,
            "share_screened_design": float(lin.q_pass), "share_landmark_design": 0.5}
    if order is not None:
        diag = pl.run_diagnostics(order, data.donor, data.lib, time=data.tau if mode == dsg.ORACLE else None,
                                  n_lineage=lin.N_L)
        rule = diag["donor_rule"]
        cols.update({"ordering_status": str(diag["status"]), "n_finite": float(diag["n_finite"]),
                     "n_excluded": float(diag["n_excluded"]), "n_nonfinite": float(diag["n_nonfinite"]),
                     "n_left_out": float(data.n - diag["n_finite"]), "auc": float(diag["auc"]),
                     "auc_flag": float(diag["auc_flag"]), "n_components": float(diag["n_components"]),
                     "components_flag": float(diag["components_flag"]), "n_hvg": float(order.n_hvg),
                     "spearman_u_ustar": _spearman(order.u, data.u_star), "n_donors": float(diag["n_donors"]),
                     "d_kish": float(diag["d_kish"]), "top_donor_share": float(diag["top_donor_share"]),
                     "donor_rule_pass": float(rule["pass"]), "n_donors_meeting": float(rule["n_donors_meeting"]),
                     "min_donors": float(rule["min_donors"]),
                     "min_cells_per_tertile": float(rule["min_cells_per_tertile"]),
                     "min_cells_key": float(rule["min_cells_key"]),
                     "cramers_v_donor": float(diag["cramers_v_donor"]),
                     "spearman_lib_u": float(diag["spearman_lib_u"]), "gap": float(diag["gap"]),
                     "gap_flag": float(diag["gap_flag"])})
    if full is not None:
        delay0 = np.array([p.mechanism in dsg.DELAY0 for p in data.pairs])
        screened, landmark = full.pair_screened, full.landmark
        n0 = int(delay0.sum())
        cols.update({"n_screened": float(screened.sum()), "n_landmark_tf": float(landmark.sum()),
                     "n_delay0": float(n0), "n_delay0_screened": float((delay0 & screened).sum()),
                     "n_delay0_landmark": float((delay0 & landmark).sum()),
                     "n_landmark_pool": float((delay0 & screened & landmark).sum()),
                     "share_screened_delay0": float((delay0 & screened).sum() / n0) if n0 else math.nan,
                     "share_landmark_delay0": float((delay0 & landmark).sum() / n0) if n0 else math.nan})
        cols.update({f"df_{name}": float(v) for name, v in pl.reference_df(data.donor, full.u).items()
                     if math.isfinite(v)})
        cols.update(ordering_gene_columns(data, full))
    for kind, res in blocks.items():
        cols.update(half_summary(res, kind))
    return cols


def _with_truth(truth_cols: Mapping[str, np.ndarray], cols: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The truth columns of a statistic, the columns of a procedure on it, and the columns that need both: the
    unoriented estimate and the two sign errors."""
    out = dict(truth_cols)
    out.update(cols)
    out.update(sign_columns(out["estimate"], out["truth_oriented"], out["truth"], out["s_hat"]))
    return out


def analyse_mode(out: _Rows, ctx: Context, data: Data, base: Sequence[Mapping], mode: str,
                 halves: Mapping[str, Sequence[pl.Half]], extras: bool) -> dict:
    """Every method row of one pseudotime mode on a dataset, added to ``out``; returns the columns of the
    dataset row of the mode (without its wall times)."""
    st = data.streams
    windows = dsg.WINDOWS
    source = mode_source(mode, data)
    planned = [(pl.METHOD_OF_KIND[kind], kind, ALL) for kind in halves]
    planned += [("M6", "", FIRST), ("M3", "", FIRST)] if extras else []
    with out.timed(f"{mode}.ordering"):
        order, full, failure = full_run(source, data)
    labels = None
    if full is not None:                                # the labels of the half compositions: a data error there
        labels, failure = _attempt("pseudo-states", lambda: pl.state_labels(data.root, data.terminal))
    if labels is None:                                  # ... is a failure of the mode, as a failed run is
        rows = run_columns(base, mode, ADJUSTED, None)
        for method, kind, design_row in planned:
            out.lost(method, mode, rows, {"design_row": design_row, "halves": kind, "quantity": THETA_P}, windows,
                     failure)
        with out.timed(f"{mode}.diagnostics"):
            cols = dataset_columns(ctx, data, mode, order, None, {})
        return dict(cols, status=failure[0], note=failure[1])

    rows = run_columns(base, mode, ADJUSTED, full)
    s_hat = full.stack("s")
    truth_p, truth_s, truth_d = theta_truth(data, s_hat, THETA_P), theta_truth(data, s_hat, THETA_S), delta_truth(data)
    state, states = labels
    k = data.truth.bandwidth_index(dsg.H)
    blocks: dict[str, pl.M7Result] = {}
    for kind, hv in halves.items():
        with out.timed(f"{mode}.halves_{kind}"):
            blocks[kind] = pl.m7_block(data.X, data.donor, data.ix, data.iy, full, hv, source,
                                       lambda kd, h: common.rng(st.half_root(kd, h)),
                                       null_theta_p=truth_p["truth_oriented"],
                                       null_theta_s=truth_s["truth_oriented"],
                                       null_delta_half=truth_d["truth_oriented"], state=state, states=states)
    with out.timed(f"{mode}.rows"):
        for kind, res in blocks.items():
            method = pl.METHOD_OF_KIND[kind]
            fixed = {"design_row": ALL, "halves": kind, "quantity": THETA_P}
            cols = _with_truth(truth_p, inference_columns(res.theta_p, truth_p["truth_oriented"],
                                                          COMPARATORS if kind == "donor" else ()))
            cols.update({"peak_lag": full.stack("peak_lag"), "at_boundary": _flags(full.stack("at_boundary")),
                         "peak_lag_low": res.peak_lag_low, "peak_lag_high": res.peak_lag_high,
                         "peak_lag_n": res.peak_lag_n.astype(float), "peak_lag_true": data.truth.peak_lag[:, :, k],
                         "peak_lag_true_sec": data.truth.peak_lag_sec})
            out.pairs(method, mode, rows, fixed, cols, windows)
            if kind != "donor":
                continue                                # M8 and M9 are procedures on the donor halves
            cols = _with_truth(truth_s, inference_columns(res.theta_s, truth_s["truth_oriented"]))
            out.pairs("M8", mode, rows, dict(fixed, quantity=THETA_S), cols, windows, select=full.landmark)
            cols = _with_truth(truth_d, inference_columns(res.delta_half, truth_d["truth_oriented"]))
            out.pairs("M9", mode, rows, dict(fixed, quantity=DELTA_HALF), cols, None, select=full.both_monotone)
    if extras:
        fixed = {"design_row": FIRST, "halves": "", "quantity": THETA_P}
        with out.timed(f"{mode}.M6"):
            m6, failure = _attempt("M6", lambda: naive.m6(full.run, data.X, data.ix, data.iy,
                                                          common.rng(st.method("M6")), B=ctx.B,
                                                          s=full.orientation(), fit=full.fit, spearman=False))
        if m6 is None:
            out.lost("M6", mode, rows, fixed, windows, failure)
        else:
            cols = _with_truth(truth_p, _windows([interval_columns(m6.theta_p[lam], truth_p["truth_oriented"][:, w])
                                                  for w, lam in enumerate(windows)]))
            v_m7 = np.where(blocks["donor"].theta_p.estimable, blocks["donor"].theta_p.variance, np.nan)
            with np.errstate(divide="ignore", invalid="ignore"):
                cols.update({"v_m7": v_m7, "v_ratio": np.where(cols["variance"] > 0, v_m7 / cols["variance"], np.nan)})
            out.pairs("M6", mode, rows, fixed, cols, windows,
                      ok=np.isfinite(cols["estimate"]) & np.isfinite(cols["lower"]) & np.isfinite(cols["upper"]))
        with out.timed(f"{mode}.M3"):
            m3, failure = _attempt("M3", lambda: naive.m3(full.run, data.X, data.ix, data.iy,
                                                          common.rng(st.method("M3")), B=ctx.B,
                                                          s=full.orientation(), fit=full.fit))
        if m3 is None:
            out.lost("M3", mode, rows, fixed, windows, failure)
        else:
            cols = _with_truth(truth_p, _windows([null_test_columns(m3.windows[lam]) for lam in windows]))
            out.pairs("M3", mode, rows, fixed, cols, windows, ok=np.isfinite(cols["p_value"]))
    with out.timed(f"{mode}.diagnostics"):
        cols = dataset_columns(ctx, data, mode, order, full, blocks)
    return dict(cols, status=DECIDED)


# ----------------------------------------------------------------------------
# The two-group placebo
# ----------------------------------------------------------------------------


def placebo_truths(ctx: Context, data: Data) -> tuple[truth.TwoGroupTruth, truth.TwoGroupTruth]:
    """The truth of the two-group placebo with donor-adjusted curves and its theta_expected: theta_P of the
    mean, over the within-group reorderings of ``<dataset>.two_group_expected``, of the ``leadlag.curves`` curves
    of the cell expectations E[x_i] (the truth; ``sim.leadlag_truth``) and of the observed x (theta_expected of
    ``leadlag.placebo_details`` (iii)), on the same reorderings."""
    orders = truth.two_group_orders(common.rng(data.streams.two_group_expected()), data.root, ctx.n_reorder)
    expected = truth.cell_expectation(data.eta, data.lib, zero_prob=data.zero_prob)
    return (truth.two_group_truth(None, expected, data.root, data.donor, data.ix, data.iy, orders=orders),
            truth.two_group_truth(None, data.X, data.root, data.donor, data.ix, data.iy, orders=orders))


def analyse_placebo(out: _Rows, ctx: Context, data: Data, base: Sequence[Mapping],
                    halves: Mapping[str, Sequence[pl.Half]]) -> dict:
    """The two-group placebo of a dataset: one placebo ordering, the order within each group drawn again in
    every half, M3 and M7 (M7c on cell halves) with donor-adjusted and with unadjusted curves, each judged
    against the truth of the placebo and against theta_expected.  Returns the columns of its dataset row.

    What every placebo row rests on (the pseudo-state labels, the placebo orderings of the dataset and of its
    halves, the truth and theta_expected) is made first, each step under the failure guard of the rows: when one
    raises for the data, every planned placebo row of both curve variants is written with the failure, the
    dataset row of the placebo carries it, and the rows of the other modes are untouched."""
    st = data.streams
    windows = dsg.WINDOWS
    mode = dsg.TWO_GROUP
    fixed = {"design_row": FIRST, "quantity": THETA_P}
    planned = [(pl.METHOD_OF_KIND[kind], kind) for kind in halves] + [("M3", "")]
    cols_row = {"design": ctx.design.name, "design_row": FIRST, "mode": mode, "n_cells": float(data.n),
                "n_reorder": float(ctx.n_reorder), "status": DECIDED}

    def orderings():
        source = pl.TwoGroupOrderings(data.root)
        order = source.full(common.rng(st.two_group()))
        return _Kept(order), {kind: pl.half_orderings(source, hv, lambda kd, h: common.rng(st.two_group(kd, h)))
                              for kind, hv in halves.items()}

    labels, failure = _attempt("pseudo-states", lambda: pl.state_labels(data.root, data.terminal))
    made = truths = None
    if failure is None:
        with out.timed(f"{mode}.orderings"):
            made, failure = _attempt("placebo orderings", orderings)
    if failure is None:
        with out.timed(f"{mode}.truth"):
            truths, failure = _attempt("placebo truth", lambda: placebo_truths(ctx, data))
    if failure is not None:
        for curves in (ADJUSTED, UNADJUSTED):
            rows = run_columns(base, mode, curves, None)
            for method, kind in planned:
                out.lost(method, f"{mode}.{curves}", rows, dict(fixed, halves=kind), windows, failure)
        return dict(cols_row, status=failure[0], note=failure[1])
    (state, states), (kept_full, kept), (expected, observed) = labels, made, truths
    zero = np.zeros((len(base), len(windows)))
    for curves, adjust in ((ADJUSTED, True), (UNADJUSTED, False)):
        prefix = f"{mode}.{curves}"
        with out.timed(f"{mode}.full"):
            _, full, failure = full_run(kept_full, data, adjust=adjust)
        if full is None:
            rows = run_columns(base, mode, curves, None)
            for method, kind in planned:
                out.lost(method, prefix, rows, dict(fixed, halves=kind), windows, failure)
            cols_row.update(status=failure[0], note=failure[1])
            continue
        rows = run_columns(base, mode, curves, full)
        s_hat = full.stack("s")
        nan = np.full(zero.shape, np.nan)
        if adjust:                                      # the expected curves have their own orientation
            tcols = truth_columns(expected.a_p, expected.s, expected.theta_p, nan, s_hat)
            tcols.update({"a_expected": observed.a_p,
                          "theta_expected": np.where(observed.a_p == 0, 0.0, s_hat * observed.a_p)})
        else:                                           # P3: both are 0 for unadjusted curves
            tcols = truth_columns(zero, nan, zero, nan, s_hat)
            tcols.update({"a_expected": zero, "theta_expected": zero})
        for kind, hv in halves.items():
            with out.timed(f"{mode}.halves_{kind}"):
                stats = pl.half_statistics(data.X, data.donor, data.ix, data.iy, full, hv, kept[kind], state=state,
                                           states=states)
                df = pl.reference_df(data.donor, full.u)
                res = pl.half_inference(full, stats, df, null_theta_p=tcols["truth_oriented"])
                res_expected = pl.half_inference(full, stats, df, null_theta_p=tcols["theta_expected"])
            cols = _with_truth(tcols, inference_columns(res.theta_p, tcols["truth_oriented"],
                                                        COMPARATORS if kind == "donor" else ()))
            cols.update(expected_columns(res_expected.theta_p))
            out.pairs(pl.METHOD_OF_KIND[kind], prefix, rows, dict(fixed, halves=kind), cols, windows)
            if adjust:
                cols_row.update(half_summary(res, kind))
        with out.timed(f"{mode}.M3"):
            m3, failure = _attempt("M3", lambda: naive.m3(full.run, data.X, data.ix, data.iy,
                                                          common.rng(st.method("M3", two_group=True)), B=ctx.B,
                                                          s=full.orientation(), fit=full.fit))
        if m3 is None:
            out.lost("M3", prefix, rows, dict(fixed, halves=""), windows, failure)
            continue
        cols = _with_truth(tcols, _windows([null_test_columns(m3.windows[lam]) for lam in windows]))
        out.pairs("M3", prefix, rows, dict(fixed, halves=""), cols, windows, ok=np.isfinite(cols["p_value"]))
    return cols_row


# ----------------------------------------------------------------------------
# One dataset
# ----------------------------------------------------------------------------


def has_extras(design, r: int) -> bool:
    """Whether replicate ``r`` is one of the first 100 datasets of a mimic design, which also run M6, M3 and the
    two-group placebo (``sim.leadlag_methods``); never in a full-size design."""
    return int(r) in dsg.design(design).extra


def analyse(ctx: Context, r: int, *, timing: bool = False, extras: bool | None = None) -> list[dict]:
    """The record rows of replicate ``r`` of the design of ``ctx`` (module docstring; the dataset is generated
    from its labels and nothing is written).

    ``timing``: analyse the timing-only dataset ``<design>.timing<r>`` instead (its rows are not records).
    ``extras``: run the rows of the first 100 datasets or not, whatever ``r`` (for a timing dataset); by default
    the rule of the design decides.  The wall times of the blocks are the columns ``seconds_<block>`` of the
    dataset rows, the only values that differ between two calls.
    """
    d = ctx.design
    extras = has_extras(d, r) if extras is None else bool(extras)
    out = _Rows(r)
    start = time.perf_counter()
    with out.timed("dataset"):
        data = load_dataset(ctx, r, timing=timing, keep_rates=extras)
        halves = draw_halves(d, data.donor, data.streams)
        base = pair_columns(ctx, data)
    summaries = {mode: analyse_mode(out, ctx, data, base, mode, halves, extras) for mode in d.modes}
    if extras:
        summaries[dsg.TWO_GROUP] = analyse_placebo(out, ctx, data, base, halves)
    total = time.perf_counter() - start
    for mode, cols in summaries.items():
        seconds = {f"seconds_{name[len(mode) + 1:]}": v for name, v in out.seconds.items()
                   if name.startswith(mode + ".")}
        status = cols.pop("status")
        out.add(DATASET, mode, status, cols, {"extras": float(extras)}, seconds,
                {"seconds_dataset": out.seconds["dataset"], "seconds_total": total})
    return out.rows
