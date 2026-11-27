"""One dataset of the core design, of a one-factor design or of the tier 2 core variant, analysed as record rows.

Keys followed:

* ``sim.leadlag_core``, ``sim.leadlag_ofat``, ``sim.leadlag_tier2`` (1): the designs (``core``, ``ofat1`` to
  ``ofat9``, ``core_n10000``), their modes and their pairs; a one-factor design takes the parameter sets of the
  core and ofat9 is analysed under both libraries, both judged against the truth under the non-dominant library;
* ``sim.leadlag_pseudotime_modes``: the oracle ordering (the quantile time of u*; M1 and M2 take tau as the
  DPT-scale time), the gene-split ordering (the DPT protocol on the ordering genes; M1 and M2 take the DPT scaled
  to [0, 1]) and, in the core, the in-sample ordering (the focal genes added to the candidates);
* ``sim.leadlag_methods``: every statistic at the three windows from one set of curves; the screen outcome of
  every pair on the dataset's own u; the methods of each design and mode with their B (the rows of
  ``design.methods``): M1 (one-sided and two-sided), M2, M3, M4, M5, M5z, M6 (intervals of theta_P, theta_S and
  Delta_half), M11, M12 and M13 in the oracle and gene-split modes of the core, M1, M3 and M6 in a one-factor
  design, point estimates of theta_P only in the in-sample mode, and M3 at h = 0.025 and 0.10 for M_flat, M_ident
  and M_unrel in the oracle mode of the core;
* ``leadlag.naive_methods``, ``leadlag.secondary_estimands``, ``leadlag.theta_p``, ``leadlag.theta_s``,
  ``leadlag.evaluability_screen``: the definitions, through ``sagmb.leadlag.pipeline``, ``naive`` and ``resid``;
* ``sim.leadlag_truth``: the truths that a row is judged against (A*, s_true, theta_true = s_true A*, the
  oriented truth s_hat A*, the secondary truth, the truths of the peak lag, of Delta_half and of r_res), read from
  the pool truths of the design under its own law;
* ``leadlag.size_formula`` (i): the predicted size of M3 of each pair that the comparison names, in the oracle
  mode of the core: unrelated curves for M_flat and M_unrel at h = 0.025, 0.05 and 0.10, related curves for
  M_ident at h = 0.05 with the M6 variance;
* ``sim.leadlag_metrics``: what its tables need of a dataset (rejections, coverage of the oriented truth, the
  fields of the type-S rate, biases, the screen and the class of the TF, the fidelity diagnostics of the
  ordering genes and of the ordering);
* ``sim.leadlag_streams``: the dataset label and one stream ``<dataset>.<method>`` per method, from which every
  mode, library and bandwidth starts a fresh generator; ``sim.run_rules`` (ii): one row per replicate, method
  and unit.

Use.  ``context = prepare(design, inputs, params_dir)`` loads the parameter file of the design (or builds and
saves it; a design that uses the sets of another design reads that design's file) and computes the truths of its
parameter pools; it is kept per process.  ``analyse(context, r)`` generates replicate r from its labels and
returns its rows as a DataFrame with the columns ``COLUMNS``, for ``sagmb.sim.store.run``.

Rows.  ``method`` is a method of the keys (``M1`` ... ``M13``), ``estimate`` (the point estimates), ``size_formula``
(a predicted size), ``diagnostics`` (one row per quantity of a dataset and mode) or ``timing`` (wall seconds of a
block).  A pair row is named by ``<mode>.<library>.p<pair>.<quantity>.<window>.<bandwidth>.<side>`` and carries its
factors as columns, the screen outcome, the estimated classes, the orientation and its truths.  Columns:
``COLUMNS``; the kinds of column and their missing values: ``TEXT`` (''), ``INTEGERS`` (-1, and 0 for ``B``),
``FLOATS`` (NaN), ``FLAGS`` (0, 1 or missing).

Status.  ``decided``: the row has its values (for a test a decision, for an interval its limits).  ``not finite``:
the procedure ran and the estimate, the p-value or a limit of the row is not finite.  ``failed: <error>``: the
procedure, or one it rests on, raised for its data (the message is in ``note``); the planned rows are written
with their factors and truths.  ``untestable``: the method has no interval on this run by its definition (M12 on
a run with fewer than two donors, where every donor resample is the data); the row keeps its estimate, has no
limits, no decision and no coverage, and ``note`` gives the reason.  A failure of a method never stops the dataset;
an exception that is not a failure of a method on its data is an error of the code and is raised.

Decisions.  A test rejects at ``shared.alpha`` when p <= alpha.  An interval row (M6, M12) has ``decision`` = 1
when the interval does not hold 0 and ``covers`` = 1 when it holds the truth of the row, which for theta is the
oriented truth s_hat A*.
"""
from __future__ import annotations

import dataclasses
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from sagmb import common
from sagmb.leadlag import curves as cv
from sagmb.leadlag import naive
from sagmb.leadlag import pipeline as pl
from sagmb.leadlag import resid
from sagmb.leadlag import size_formula as sf
from sagmb.sim import store
from sagmb.sim.leadlag import design as dsg
from sagmb.sim.leadlag import dgp, inputs, truth

ALPHA = float(common.PRESPECIFIED["shared"]["alpha"])
KINDS = ("core", "ofat")                    # the kinds of design analysed here (core_n10000 is of kind 'core')
H = float(dsg.H)                            # the bandwidth of every run unless a row names another
WINDOWS = tuple(float(w) for w in dsg.WINDOWS)

# values of ``method`` that are not a method of the keys
ESTIMATE, SIZE_FORMULA, DIAGNOSTICS, TIMING = "estimate", "size_formula", "diagnostics", "timing"
# values of ``quantity`` of a pair row
THETA_P, THETA_S, PEAK_LAG, DELTA_HALF, R_RES = "theta_P", "theta_S", "peak_lag", "Delta_half", "r_res"
LEGACY_D, LEAP, PRED_SIZE = "D", "leap", "pred_size"        # the score of M1 and M2, the statistic of M13, a size
ORIENTED = (THETA_P, THETA_S)               # quantities s_hat A: the truth of an interval is s_hat A*
SIGNED = (THETA_P, THETA_S, PEAK_LAG)       # quantities that use the orientation
WITH_TRUTH = (THETA_P, THETA_S, PEAK_LAG, DELTA_HALF, R_RES)
TWO_SIDED, ONE_SIDED = "two-sided", "one-sided"
SIDE_TOKEN = {"": "na", TWO_SIDED: "two", ONE_SIDED: "one"}
NO_WINDOW, NO_BANDWIDTH = "Lna", "hna"      # unit tokens of a row without a window or without a bandwidth
# kinds of row: what makes it 'decided' and what its decision is
POINT, TEST, INTERVAL = "point", "test", "interval"

DECIDED = store.DECIDED
UNTESTABLE = store.UNTESTABLE               # the method has no test or interval on this run by its definition
NOT_FINITE = "not finite"
FEW_DONORS = "M12: fewer than two donors"   # the note of an M12 row without an interval
FAILED = "failed: "                         # status of a procedure that raised: FAILED + the error name
STATISTICS = "statistics"                   # the block of the ordering, the curves and the pair statistics
# a ValueError that a procedure raises for its own data; any other ValueError is an error of the code
DATA_MESSAGES = ("at least 3 cells", "singular local-linear design", "no cell has a finite time",
                 "the library of a cell of the run must be positive")

UNRELATED_CURVES = (dsg.FLAT, "M_unrel")    # leadlag.size_formula (i): unrelated curves, three bandwidths
RELATED_CURVES = ("M_ident",)               # related curves at h = 0.05, with the M6 variance
DECILES = tuple(range(10, 100, 10))         # the deciles of detection and of R2_t of the ordering genes

TEXT = ("design", "mode", "library", "mechanism", "profile", "cell", "quantity", "variant", "side", "curves", "note")
INTEGERS = ("pair", "slot", "tf_set", "B")
FLOATS = ("window", "bandwidth", "a_hat", "s_hat", "rho0", "variance", "lower", "upper", "n_draws", "detect_x",
          "detect_y", "r2t_x", "r2t_y", "a_star", "s_true", "truth", "truth_oriented", "truth_sec", "a_star_sec",
          "s_sec", "de", "v_tot", "v_null", "seconds")
FLAGS = ("covers", "at_boundary", "consistent", "expressed", "screened", "primary_set", "evaluable", "cls_x",
         "cls_y", "landmark", "both_monotone", "reported", "truth_defined", "s_differs", "sign_error",
         "sign_error_oriented", "cls_x_true", "cls_y_true", "both_monotone_true", "by_convention", "rates_are_sizes",
         "p5")
COLUMNS = store.CORE + (
    "design", "mode", "library", "mechanism", "profile", "cell", "pair", "slot", "tf_set", "quantity", "window",
    "bandwidth", "variant", "side", "curves", "B", "n_draws", "a_hat", "s_hat", "rho0", "variance", "lower", "upper",
    "covers", "at_boundary", "consistent", "expressed", "screened", "primary_set", "evaluable", "detect_x",
    "detect_y", "r2t_x", "r2t_y", "cls_x", "cls_y", "landmark", "both_monotone", "reported", "a_star", "s_true",
    "truth", "truth_oriented", "truth_sec", "a_star_sec", "s_sec", "truth_defined", "s_differs", "sign_error",
    "sign_error_oriented", "cls_x_true", "cls_y_true", "both_monotone_true", "by_convention", "rates_are_sizes",
    "p5", "de", "v_tot", "v_null", "seconds", "note")
_PAIR_LEVEL = ("screened", "primary_set", "detect_x", "detect_y", "r2t_x", "r2t_y", "cls_x", "cls_y", "landmark",
               "both_monotone")

_CONTEXTS: dict = {}                        # the contexts of this process, by design, folder, sets and inputs


# ----------------------------------------------------------------------------
# Parameter sets and truths of a design
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Context:
    """What the analysis of every dataset of a design shares: the ``design``, the ``inputs`` and the ``lineage``
    of the design in them, its parameter sets ``params`` (``dgp.Params``), the truths of its focal pools under
    its own law (``truths``: (profile, mechanism) -> ``truth.PairTruth`` indexed by the set), the folder
    ``params_dir`` of the parameter files and the wall ``seconds`` of the two steps of :func:`prepare`."""
    design: dsg.Design
    inputs: object
    lineage: inputs.Lineage
    params: dgp.Params
    truths: Mapping[tuple[str, str], truth.PairTruth]
    params_dir: Path
    seconds: Mapping[str, float]

    def pairs(self, r: int) -> tuple[dsg.Pair, ...]:
        """The pair layout of replicate ``r`` (``design.pairs``).  With pools of fewer than 50 sets (tests) the
        set indices are taken modulo the number of sets."""
        layout = dsg.pairs(self.design, r)
        S = int(self.params.n_sets)
        if S >= dsg.N_SETS:
            return layout
        return tuple(dataclasses.replace(p, tf_set=p.tf_set % S, target_set=p.target_set % S) for p in layout)

    def label(self, r: int, timing: bool = False) -> str:
        """The dataset label of replicate ``r``, or of the timing-only dataset ``r`` (never a replicate stream)."""
        return dsg.timing_label(self.design, r) if timing else dsg.dataset_label(self.design, r)

    def dataset(self, r: int, timing: bool = False) -> dgp.Dataset:
        """The dataset of replicate ``r`` (or the timing-only dataset ``r``), generated from its label."""
        return dgp.dataset(self.design, r, self.params, self.inputs, pairs=self.pairs(r),
                           label=self.label(r, timing))

    def pair_truth(self, pairs: Sequence[dsg.Pair]) -> truth.PairTruth:
        """The truths of a dataset's pairs, one row per pair in their order (``truth.lookup``)."""
        return truth.lookup(self.truths, pairs)


def parameters(design, inp, params_dir, *, n_sets: int = dsg.N_SETS, threads: int = 2) -> dgp.Params:
    """The parameter sets of a design from ``<params_dir>/params/<design>.npz``; when the file is absent they are
    built (``dgp.build_params``) and saved.  A design that uses the sets of another design (``Design.params``: a
    one-factor design and core_n10000 take those of the core) reads that design's file, built and saved in the
    same way when absent, and evaluates the sets under its own law."""
    d = dsg.design(design)
    if dgp.params_path(params_dir, d).exists():
        return dgp.load(params_dir, d)
    base = None
    if d.params != d.name:
        base = parameters(dsg.design(d.params), inp, params_dir, n_sets=n_sets, threads=threads)
    params = dgp.build_params(d, inp, base=base, n_sets=n_sets, threads=threads)
    dgp.save(params, params_dir)
    return params


def pool_truths(design, lineage, params: dgp.Params, threads: int = 2) -> dict[tuple[str, str], truth.PairTruth]:
    """The truths of the focal pools of a design under its own law (``sim.leadlag_truth``), by (profile,
    mechanism): at the three windows and at the bandwidth runs of each mechanism, r_res included.  In ofat9 the
    law is that of the non-dominant library, against which both of its analyses are judged."""
    d = dsg.design(design)
    lw = dgp.law(d, lineage, params.kappa)
    pools = {key: truth.FocalSets(key[1], params.tf[key[0]].genes, t.a, t.amp, t.shape)
             for key, t in params.target.items()}
    return truth.pool_truths(pools, truth.design_law(lw.focal, lw.library), bandwidths=truth.bandwidth_runs(d),
                             r_res=True, threads=threads)


def prepare(design, inp, params_dir, *, n_sets: int = dsg.N_SETS, threads: int = 2) -> Context:
    """The context of a design: its parameter sets (:func:`parameters`) and its pool truths (:func:`pool_truths`).

    ``design``: a name (core, ofat1 to ofat9, core_n10000) or a ``design.Design`` of kind 'core' or 'ofat';
    ``inp``: the inputs (``inputs.load()``, ``inputs.synthetic()``); ``params_dir``: the root under which the
    parameter files lie (``<params_dir>/params/<design>.npz``); ``n_sets``: sets per focal pool when a file is
    built (50; fewer only in tests).  Kept per process: a second call with the same arguments returns the same
    object.
    """
    d = dsg.design(design)
    if d.kind not in KINDS:
        raise ValueError(f"{d.name} is not the core design, a one-factor design or the tier 2 core variant")
    root = Path(params_dir)
    key = (d, str(root), int(n_sets), id(inp))
    if key not in _CONTEXTS:
        t0 = time.perf_counter()
        params = parameters(d, inp, root, n_sets=n_sets, threads=threads)
        t1 = time.perf_counter()
        lin = inp[d.lineage] if isinstance(inp, inputs.Inputs) else inp
        truths = pool_truths(d, lin, params, threads)
        seconds = {"parameters": t1 - t0, "truths": time.perf_counter() - t1}
        _CONTEXTS[key] = Context(d, inp, lin, params, truths, root, seconds)
    return _CONTEXTS[key]


# ----------------------------------------------------------------------------
# Orderings and expression of a dataset
# ----------------------------------------------------------------------------


def scaled_dpt(dpt) -> np.ndarray:
    """The DPT scaled to [0, 1] by its largest finite value (the time of M1 and M2); NaN where it is not finite
    (a cell outside the run or outside the root's component)."""
    t = np.asarray(dpt, dtype=float)
    out = np.where(np.isfinite(t), t, np.nan)
    if np.isfinite(out).any():
        top = np.nanmax(out)
        if top > 0:
            out = out / top
    return out


def ordering(ds: dgp.Dataset, mode: str) -> tuple[pl.Ordering, np.ndarray]:
    """(ordering, DPT-scale time) of a dataset in a pseudotime mode (``sim.leadlag_pseudotime_modes``).

    Oracle: the quantile time of u*, and tau as the time of M1 and M2.  Gene-split: the DPT protocol on the
    ordering genes with the pseudo-states of the dataset, and the DPT scaled to [0, 1].  In-sample: the same
    with the focal genes appended to the ordering expression (they enter its library and the candidates).
    """
    if mode == dsg.ORACLE:
        return pl.oracle_ordering(ds.u_star), np.asarray(ds.tau, dtype=float)
    if mode not in (dsg.GENE_SPLIT, dsg.IN_SAMPLE):
        raise ValueError(f"no pseudotime mode {mode!r}")
    n_o = ds.n_ordering
    x, lib = pl.ordering_expression(ds.Y[:, :n_o], ds.Y[:, n_o:] if mode == dsg.IN_SAMPLE else None)
    order = pl.DPTOrderings(x, lib, ds.root, ds.terminal).full()
    return order, scaled_dpt(order.dpt)


def pair_index(ds: dgp.Dataset) -> tuple[np.ndarray, np.ndarray]:
    """(ix, iy): the columns of the TF and of the target of each pair in the matrix of :func:`evaluation`."""
    n_o = ds.n_ordering
    return np.asarray(ds.tf, dtype=np.int64) - n_o, np.asarray(ds.target, dtype=np.int64) - n_o


def evaluation(ds: dgp.Dataset, library: str = dsg.LIBRARIES[0]):
    """x = log1p(1e4 Y / lib) of the focal genes (cells x 2 P, CSR), with the library of the analysis:
    'lib_nondom', or 'lib_all' in ofat9."""
    return pl.evaluation_expression(ds.Y[:, ds.n_ordering:], ds.library(library))


def is_method_failure(err: BaseException) -> bool:
    """Whether an exception is a failure of a procedure on its data (rows with a failure status) and not an
    error of the code: a numerical error, or a ValueError with one of ``DATA_MESSAGES``."""
    if isinstance(err, (ArithmeticError, np.linalg.LinAlgError)):
        return True
    return isinstance(err, ValueError) and any(text in str(err) for text in DATA_MESSAGES)


def _spearman(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    with np.errstate(invalid="ignore"):
        return float(stats.spearmanr(a[ok], b[ok])[0])


# ----------------------------------------------------------------------------
# One analysis (a mode and a library) and the rows of a dataset
# ----------------------------------------------------------------------------


class _Analysis:
    """One analysis of a dataset: a pseudotime mode and a library.  It holds the factors and the truths of the
    pairs, the pair-level results of the full-data run once it exists (``set_statistics``) and the failure of
    each block that failed (``failed[block] = (status, note)``)."""

    def __init__(self, design: dsg.Design, mode: str, library: str, ds: dgp.Dataset, tr: truth.PairTruth,
                 streams: dsg.Streams):
        self.mode, self.library, self.tr, self.streams = mode, library, tr, streams
        pairs = ds.pairs
        self.P = len(pairs)
        self.ix, self.iy = pair_index(ds)
        self.lams = WINDOWS
        self.mechanism = np.array([p.mechanism for p in pairs], dtype=object)
        self.profile = np.array([p.profile for p in pairs], dtype=object)
        self.cell = np.array([p.cell for p in pairs], dtype=object)
        self.pair = np.array([p.index for p in pairs], dtype=np.int64)
        self.slot = np.array([p.slot for p in pairs], dtype=np.int64)
        self.tf_set = np.array([p.tf_set for p in pairs], dtype=np.int64)
        # sim.leadlag_methods: M_flat pairs are always analysed, and the pairs of a design whose focal detection
        # is at the screen threshold (ofat6) are reported over all pairs as primary
        self.always = (self.mechanism == dsg.FLAT) | bool(
            design.kind == "ofat" and design.focal_detection is not None
            and design.focal_detection <= cv.DETECTION_PRIMARY)
        self.failed: dict[str, tuple[str, str]] = {}
        self.stats: pl.RunStats | None = None
        self.level = {name: np.full(self.P, np.nan) for name in _PAIR_LEVEL}
        self.s_hat = np.full((self.P, len(self.lams)), np.nan)
        self.evaluable = np.full((self.P, len(self.lams)), np.nan)

    def rng(self, method: str) -> np.random.Generator:
        """A fresh generator of the method's stream of the dataset."""
        return common.rng(self.streams.method(method))

    def set_statistics(self, st: pl.RunStats) -> None:
        self.stats = st
        detect = st.n_nonzero / float(st.n_detection_cells)
        screened = np.asarray(st.pair_screened, dtype=bool)
        self.level.update(
            screened=screened.astype(float), primary_set=(screened | self.always).astype(float),
            detect_x=detect[self.ix], detect_y=detect[self.iy], r2t_x=st.r2_t[self.ix], r2t_y=st.r2_t[self.iy],
            cls_x=st.cls[self.ix].astype(float), cls_y=st.cls[self.iy].astype(float),
            landmark=st.landmark.astype(float), both_monotone=st.both_monotone.astype(float))
        self.s_hat = st.stack("s")
        self.evaluable = st.stack("evaluable").astype(float)


def _same(a: float, b: float) -> bool:
    return bool(np.isfinite(a) and abs(float(a) - float(b)) < 1e-12)


def _truth_columns(tr: truth.PairTruth, quantity: str, sel: np.ndarray, lams: tuple[float, ...],
                   h: float) -> dict[str, np.ndarray]:
    """The truth columns of the rows (pairs ``sel`` x windows ``lams``, pair-major) of one quantity at the
    bandwidth ``h`` (a row without a bandwidth reads the classes of the truth curves at h = 0.05)."""
    W = max(len(lams), 1)
    hi = tr.bandwidth_index(h if np.isfinite(h) else H)
    wi = [tr.window_index(lam) for lam in lams]

    def pwh(name: str) -> np.ndarray:
        return getattr(tr, name)[np.ix_(sel, wi, [hi])][:, :, 0].astype(float).ravel()

    def pw(name: str) -> np.ndarray:
        return getattr(tr, name)[np.ix_(sel, wi)].astype(float).ravel()

    def ph(name: str) -> np.ndarray:
        return np.repeat(getattr(tr, name)[sel, hi].astype(float), W)

    def p(name: str) -> np.ndarray:
        return np.repeat(getattr(tr, name)[sel].astype(float), W)

    nan = np.full(sel.size * W, np.nan)
    out = {k: nan for k in ("a_star", "s_true", "truth", "truth_sec", "a_star_sec", "s_sec")}
    if quantity == THETA_P and lams:
        out.update(a_star=pwh("a_p"), s_true=pwh("s"), truth=pwh("theta_p"), a_star_sec=pw("a_p_sec"),
                   s_sec=pw("s_sec"), truth_sec=pw("theta_p_sec"))
    elif quantity == THETA_S and lams:
        out.update(a_star=pwh("a_s"), s_true=pwh("s"), truth=pwh("theta_s"), a_star_sec=pw("a_s_sec"),
                   s_sec=pw("s_sec"), truth_sec=pw("theta_s_sec"))
    elif quantity == PEAK_LAG and lams:
        out.update(s_true=pwh("s"), truth=pwh("peak_lag"), s_sec=pw("s_sec"), truth_sec=pw("peak_lag_sec"))
    elif quantity == DELTA_HALF:
        out.update(truth=ph("delta_half"), truth_sec=p("delta_half_sec"))
    elif quantity == R_RES:
        out.update(truth=ph("r_res"))
    out["truth_defined"] = np.isfinite(out["truth"]).astype(float) if quantity in WITH_TRUTH else nan
    cx, cy = ph("cls_x"), ph("cls_y")
    out.update(cls_x_true=cx, cls_y_true=cy, by_convention=p("by_convention"), rates_are_sizes=p("rates_are_sizes"),
               p5=p("p5"), both_monotone_true=((cx == cv.MONOTONE) & (cy == cv.MONOTONE)).astype(float))
    return out


def unit(mode: str, library: str, pair: int, quantity: str, window: float = float("nan"),
         bandwidth: float = float("nan"), side: str = "") -> str:
    """The unit string of a pair row: ``<mode>.<library>.p<iii>.<quantity>.<window>.<bandwidth>.<side>`` with the
    tokens L005, L010, L020 (``Lna`` without a window), h0025, h005, h010 (``hna`` without a bandwidth) and two,
    one or na for the side of the test."""
    w = dsg.window_token(window) if np.isfinite(window) else NO_WINDOW
    b = dsg.bandwidth_token(bandwidth) if np.isfinite(bandwidth) else NO_BANDWIDTH
    return f"{mode}.{library}.p{int(pair):03d}.{quantity}.{w}.{b}.{SIDE_TOKEN[side]}"


def _flag(condition, valid) -> np.ndarray:
    """1.0 where ``condition``, 0.0 elsewhere, NaN where not ``valid``."""
    return np.where(valid, np.asarray(condition, dtype=float), np.nan)


class _Rows:
    """The rows of one dataset as chunks of columns, and the wall time of its blocks."""

    def __init__(self, design: dsg.Design, r: int):
        self.design, self.r = design, int(r)
        self.chunks: list[tuple[int, dict]] = []
        self.seconds: dict[tuple[str, str, str], float] = {}

    # -- blocks ---------------------------------------------------------------------------------------------------

    @contextmanager
    def timed(self, mode: str, library: str, block: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            key = (mode, library, block)
            self.seconds[key] = self.seconds.get(key, 0.0) + time.perf_counter() - start

    def run(self, an: _Analysis, block: str, fn: Callable, needs: Sequence[str] = ()):
        """``fn()``, timed under ``block``.  None when a block of ``needs`` failed (this block then has its
        failure) or when ``fn`` raises a failure of a method on its data (:func:`is_method_failure`); any other
        exception passes."""
        for need in needs:
            if need in an.failed:
                an.failed[block] = an.failed[need]
                return None
        with self.timed(an.mode, an.library, block):
            try:
                return fn()
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as err:
                if not is_method_failure(err):
                    raise
                an.failed[block] = (FAILED + type(err).__name__, f"{block}: {err}")
                return None

    # -- rows -----------------------------------------------------------------------------------------------------

    def emit(self, an: _Analysis, block: str, method: str, quantity: str, kind: str, *, sel=None,
             lams: Sequence[float] = (), h: float = H, side: str = "", variant: str = "", B: int = 0,
             curves: str = "", values: Callable[[], dict] | None = None, untestable: str = "") -> None:
        """The rows of one method and quantity: the pairs ``sel`` (all by default) at the windows ``lams`` (one
        row per pair without them), pair-major.  ``values()`` gives the columns of the result as arrays with the
        pairs of ``sel`` on axis 0, (pairs,) or (pairs, windows); it is not called when ``block`` failed, and
        the rows then carry the failure.  ``kind``: 'point' (decided with a finite estimate), 'test' (a p-value
        and its decision) or 'interval' (limits, the decision that 0 is outside, coverage of the truth).
        ``untestable``: the reason why the method has no test or interval on this run by its definition; the rows
        without one then have the status 'untestable' in place of 'not finite', and the reason as their note."""
        sel = np.arange(an.P) if sel is None else np.asarray(sel, dtype=np.int64)
        lams = tuple(float(x) for x in lams)
        W = max(len(lams), 1)
        n = sel.size * W
        if n == 0:
            return
        failure = an.failed.get(block)
        vals = values() if failure is None and values is not None else {}

        def col(name: str) -> np.ndarray:
            v = vals.get(name)
            if v is None:
                return np.full(n, np.nan)
            a = np.asarray(v, dtype=float)
            return np.broadcast_to(a[:, None] if a.ndim == 1 else a, (sel.size, W)).ravel()

        def level(a: np.ndarray) -> np.ndarray:
            return np.repeat(a[sel], W)

        wi = [an.lams.index(lam) for lam in lams]
        window = np.tile(np.asarray(lams, dtype=float), sel.size) if lams else np.full(n, np.nan)
        # a row with a window, at h = 0.05 or without a bandwidth, reads the full-data run of the analysis
        full = bool(lams) and (not np.isfinite(h) or _same(h, H))
        s_hat = col("s_hat")
        if "s_hat" not in vals and full:                # the orientation of the pair at the window
            s_hat = an.s_hat[np.ix_(sel, wi)].ravel()
        tr = _truth_columns(an.tr, quantity, sel, lams, h)
        a_star, truth_true = tr["a_star"], tr["truth"]
        if quantity in ORIENTED:                        # s_hat A*; a truth of 0 needs no orientation
            oriented = np.where(a_star == 0.0, 0.0, s_hat * a_star)
        else:
            oriented = truth_true
        est, p, lower, upper, variance = col("estimate"), col("p_value"), col("lower"), col("upper"), col("variance")
        decision, covers = np.full(n, np.nan), np.full(n, np.nan)
        ok = np.isfinite(est)
        if kind == TEST:
            decision = _flag(p <= ALPHA + 1e-12, np.isfinite(p))
            ok &= np.isfinite(p)
        elif kind == INTERVAL:
            limits = np.isfinite(lower) & np.isfinite(upper)
            decision = _flag(~((lower <= 0.0) & (0.0 <= upper)), limits)
            covers = _flag((lower <= oriented) & (oriented <= upper), limits & np.isfinite(oriented))
            ok &= limits & np.isfinite(variance)
        with np.errstate(invalid="ignore"):
            se = np.sqrt(np.where(variance >= 0.0, variance, np.nan))
        s_true = tr["s_true"]
        chunk = {
            "method": method,
            "unit": np.array([unit(an.mode, an.library, i, quantity, w, h, side)
                              for i, w in zip(level(an.pair), window)], dtype=object),
            "decision": decision, "p_value": p, "estimate": est, "se": se,
            "status": failure[0] if failure else np.where(ok, DECIDED, UNTESTABLE if untestable
                                                          else NOT_FINITE).astype(object),
            "note": failure[1] if failure else np.where(ok, "", untestable).astype(object),
            "mode": an.mode, "library": an.library, "mechanism": level(an.mechanism), "profile": level(an.profile),
            "cell": level(an.cell), "pair": level(an.pair), "slot": level(an.slot), "tf_set": level(an.tf_set),
            "quantity": quantity, "window": window, "bandwidth": h, "variant": variant, "side": side,
            "curves": curves, "B": int(B), "n_draws": col("n_draws"), "a_hat": col("a_hat"), "s_hat": s_hat,
            "rho0": col("rho0"), "variance": variance, "lower": lower, "upper": upper, "covers": covers,
            "at_boundary": col("at_boundary"), "consistent": col("consistent"), "expressed": col("expressed"),
            "evaluable": an.evaluable[np.ix_(sel, wi)].ravel() if full else np.full(n, np.nan),
            "truth_oriented": oriented, "de": col("de"), "v_tot": col("v_tot"), "v_null": col("v_null"),
        }
        chunk.update({name: level(an.level[name]) for name in _PAIR_LEVEL})
        if quantity == THETA_S:                         # reported for the pairs with a TF of landmark class
            chunk["reported"] = chunk["landmark"]
        elif quantity == DELTA_HALF:                    # reported for the pairs with two monotone genes
            chunk["reported"] = chunk["both_monotone"]
        else:
            chunk["reported"] = np.where(np.isnan(chunk["screened"]), np.nan, 1.0)
        chunk.update(tr)
        if quantity in SIGNED:
            chunk["s_differs"] = _flag(s_hat != s_true, np.isfinite(s_hat) & np.isfinite(s_true))
        if quantity in ORIENTED:
            for name, t in (("sign_error", truth_true), ("sign_error_oriented", oriented)):
                with np.errstate(invalid="ignore"):
                    chunk[name] = _flag(est * t < 0.0, np.isfinite(est) & np.isfinite(t) & (est != 0.0) & (t != 0.0))
        self.chunks.append((n, chunk))

    def diagnostic(self, an: _Analysis, name: str, value, note: str = "") -> None:
        """One row of method ``diagnostics``: the quantity ``name`` of the dataset in this mode and library."""
        value = float(value)
        self.chunks.append((1, {"method": DIAGNOSTICS, "unit": f"{an.mode}.{an.library}.{name}", "estimate": value,
                                "status": DECIDED if np.isfinite(value) else NOT_FINITE, "note": note,
                                "mode": an.mode, "library": an.library, "quantity": name}))

    def frame(self) -> pd.DataFrame:
        """Every row of the dataset with the columns ``COLUMNS``; the wall time of each block as rows of method
        ``timing`` (unit ``[<mode>.][<library>.]<block>``, the seconds in ``seconds``)."""
        chunks = list(self.chunks)
        for (mode, library, block), seconds in self.seconds.items():
            chunks.append((1, {"method": TIMING, "unit": ".".join(t for t in (mode, library, block) if t),
                               "status": DECIDED, "mode": mode, "library": library, "quantity": block,
                               "seconds": float(seconds)}))
        text = TEXT + ("method", "unit", "status")
        flags = FLAGS + ("decision",)
        out = {}
        for name in COLUMNS:
            if name == "replicate":
                out[name] = np.full(sum(n for n, _ in chunks), self.r, dtype=np.int64)
                continue
            if name == "design":
                out[name] = np.full(sum(n for n, _ in chunks), self.design.name, dtype=object)
                continue
            if name in text:
                parts = [np.broadcast_to(np.asarray(c.get(name, ""), dtype=object), (n,)) for n, c in chunks]
                out[name] = np.concatenate(parts).astype(object)
            elif name in INTEGERS:
                none = 0 if name == "B" else -1
                out[name] = np.concatenate([np.broadcast_to(np.asarray(c.get(name, none), dtype=np.int64), (n,))
                                            for n, c in chunks])
            else:
                v = np.concatenate([np.broadcast_to(np.asarray(c.get(name, np.nan), dtype=float), (n,))
                                    for n, c in chunks])
                if name in flags:
                    missing = np.isnan(v)
                    out[name] = pd.arrays.IntegerArray(np.where(missing, 0, v).astype(np.int8), missing)
                else:
                    out[name] = v
        return pd.DataFrame(out, columns=list(COLUMNS))


# ----------------------------------------------------------------------------
# Methods
# ----------------------------------------------------------------------------


def _stack(by_window: Mapping[float, object], lams: Sequence[float], name: str) -> np.ndarray:
    """A field of the per-window results of a method as (pairs, windows)."""
    return np.stack([np.asarray(getattr(by_window[lam], name), dtype=float) for lam in lams], axis=1)


def _null_values(tests: Mapping[float, naive.NullTest], lams: Sequence[float]) -> dict:
    est, s = _stack(tests, lams, "estimate"), _stack(tests, lams, "s")
    return {"estimate": est, "s_hat": s, "a_hat": s * est, "p_value": _stack(tests, lams, "p"),
            "variance": _stack(tests, lams, "variance"), "n_draws": _stack(tests, lams, "n_draws")}


def _interval_values(iv, lams: Sequence[float] = (), s: Mapping[float, np.ndarray] | None = None) -> dict:
    """The columns of ``naive.Interval`` results: one per window (a mapping) or one without a window."""
    if not lams:
        return {"estimate": iv.estimate, "lower": iv.lower, "upper": iv.upper, "variance": iv.variance,
                "n_draws": iv.n_draws}
    out = {name: _stack(iv, lams, name) for name in ("estimate", "lower", "upper", "variance", "n_draws")}
    if s is not None:
        out["s_hat"] = np.stack([np.asarray(s[lam], dtype=float) for lam in lams], axis=1)
        out["a_hat"] = out["s_hat"] * out["estimate"]
    return out


def _draws(m: dsg.Method, B) -> int:
    """The draws of a method row: its B of the design, or the caller's (an int, or a mapping by method name)."""
    if B is None:
        return int(m.B)
    if isinstance(B, Mapping):
        return int(B.get(m.name, m.B))
    return int(B)


def _estimates(out: _Rows, an: _Analysis, names: Sequence[str], X, lib) -> None:
    """The point estimates of the mode: theta_P (with the peak lag, except where the keys ask for theta_P only),
    theta_S, Delta_half and r_res, as the design lists them."""
    st, lams = an.stats, an.lams
    if THETA_P in names:
        out.emit(an, STATISTICS, ESTIMATE, THETA_P, POINT, lams=lams, values=lambda: {
            "estimate": st.stack("theta_p"), "a_hat": st.stack("a_p"), "rho0": st.stack("rho0")})
        if an.mode != dsg.IN_SAMPLE:
            out.emit(an, STATISTICS, ESTIMATE, PEAK_LAG, POINT, lams=lams, values=lambda: {
                "estimate": st.stack("peak_lag"), "at_boundary": st.stack("at_boundary")})
    if THETA_S in names:
        out.emit(an, STATISTICS, ESTIMATE, THETA_S, POINT, lams=lams, values=lambda: {
            "estimate": st.stack("theta_s"), "a_hat": st.stack("a_s")})
    if DELTA_HALF in names:
        out.emit(an, STATISTICS, ESTIMATE, DELTA_HALF, POINT, values=lambda: {"estimate": st.delta_half})
    if R_RES in names:
        r = out.run(an, R_RES, lambda: resid.r_res(st.run, X, an.ix, an.iy, lib, fit=st.fit), needs=(STATISTICS,))
        out.emit(an, R_RES, ESTIMATE, R_RES, POINT, values=lambda: {"estimate": r})


def _method(out: _Rows, an: _Analysis, m: dsg.Method, B: int, X, lib, t, names: Sequence[str],
            iaaft_iter: int | None):
    """One method row of the design on the full-data run of the analysis (the main rows, at h = 0.05).  Returns
    the result of the method, None when it failed."""
    st, lams, ix, iy, name = an.stats, an.lams, an.ix, an.iy, m.name
    need = (STATISTICS,)
    if name in ("M1", "M2"):
        fn = naive.m2 if name == "M2" else naive.m1
        res = out.run(an, name, lambda: fn(t, X, ix, iy, an.rng(name), B=B), needs=need)
        for side, p in ((ONE_SIDED, "p_leads"), (TWO_SIDED, "p_two_sided")):
            out.emit(an, name, name, LEGACY_D, TEST, h=np.nan, side=side, B=B, values=lambda: {
                "estimate": res.d, "p_value": getattr(res, p), "variance": naive.draw_variance(res.draws),
                "n_draws": res.n_draws, "consistent": res.consistent, "expressed": res.expressed})
    elif name in ("M3", "M4", "M5", "M5z"):
        if name == "M3":
            call = lambda: naive.m3(st.run, X, ix, iy, an.rng(name), B=B, s=st.orientation(), fit=st.fit)
        elif name == "M4":
            call = lambda: naive.m4(st.fit.m, ix, iy, an.rng(name), B=B, s=st.orientation())
        elif name == "M5":
            call = lambda: naive.m5(st.fit.m, ix, iy, an.rng(name), B=B, s=st.orientation(),
                                    max_iter=naive.IAAFT_MAX_ITER if iaaft_iter is None else int(iaaft_iter))
        else:
            call = lambda: naive.m5z(st.fit.m, ix, iy, an.rng(name), B=B, s=st.orientation())
        res = out.run(an, name, call, needs=need)
        out.emit(an, name, name, THETA_P, TEST, lams=lams, side=TWO_SIDED, B=B,
                 values=lambda: _null_values(res.windows if name == "M3" else res, lams))
    elif name == "M6":
        res = out.run(an, name, lambda: naive.m6(st.run, X, ix, iy, an.rng(name), B=B, s=st.orientation(),
                                                 fit=st.fit, spearman=THETA_S in names), needs=need)
        out.emit(an, name, name, THETA_P, INTERVAL, lams=lams, side=TWO_SIDED, B=B,
                 values=lambda: _interval_values(res.theta_p, lams, res.s))
        if THETA_S in names:
            out.emit(an, name, name, THETA_S, INTERVAL, lams=lams, side=TWO_SIDED, B=B,
                     values=lambda: _interval_values(res.theta_s, lams, res.s))
        if DELTA_HALF in names:
            out.emit(an, name, name, DELTA_HALF, INTERVAL, side=TWO_SIDED, B=B,
                     values=lambda: _interval_values(res.delta_half))
    elif name == "M11":
        res = out.run(an, name, lambda: resid.m11(st.run, X, ix, iy, lib, an.rng(name), B=B, s=st.orientation(),
                                                  fit=st.fit), needs=need)
        out.emit(an, name, name, R_RES, TEST, side=TWO_SIDED, B=B, values=lambda: {
            "estimate": res.r_res, "p_value": res.p_r_res, "variance": naive.draw_variance(res.draws_r_res),
            "n_draws": res.n_draws_r_res})
        out.emit(an, name, name, THETA_P, TEST, lams=lams, side=TWO_SIDED, B=B,
                 values=lambda: _null_values(res.theta, lams))
    elif name == "M12":
        res = out.run(an, name, lambda: resid.m12(st.run, X, ix, iy, lib, an.rng(name), B=B, fit=st.fit), needs=need)
        few = res is not None and not resid.m12_has_interval(st.run)       # one donor: no donor-cluster bootstrap
        out.emit(an, name, name, R_RES, INTERVAL, side=TWO_SIDED, B=B, values=lambda: _interval_values(res),
                 untestable=FEW_DONORS if few else "")
    elif name == "M13":
        res = out.run(an, name, lambda: naive.m13(st.u, X, ix, iy, an.rng(name), B=B), needs=need)
        out.emit(an, name, name, LEAP, TEST, lams=lams, h=np.nan, side=ONE_SIDED, B=B, values=lambda: {
            "estimate": _stack(res, lams, "estimate"), "p_value": _stack(res, lams, "p"),
            "variance": np.stack([naive.draw_variance(res[lam].draws) for lam in lams], axis=1),
            "n_draws": _stack(res, lams, "n_draws")})
    else:
        raise ValueError(f"no method {name!r} in the core and one-factor designs")
    return res


def _size_formula(out: _Rows, an: _Analysis, m: dsg.Method, B: int, X, m3, m6) -> None:
    """The rows of ``leadlag.size_formula`` (i) on the oracle run of the core.

    M3 at the other bandwidths of the row ``m`` (0.025 and 0.10) for the pairs of its mechanisms (M_flat, M_ident
    and M_unrel), each from a fresh generator of the M3 stream and with the orientation of the curves at that
    bandwidth; then the predicted size of every pair that the comparison names, as rows of method
    ``size_formula``: unrelated curves (M_flat, M_unrel) at the three bandwidths from the ACFs of the estimated
    curves and the mean ACFs of the first 20 shuffle curves of M3 at that bandwidth, and related curves (M_ident)
    at h = 0.05 from the M6 variance and the variance of the M3 shuffle draws.
    """
    st, lams = an.stats, an.lams
    sel = np.flatnonzero(np.isin(an.mechanism, m.mechanisms))
    if sel.size == 0:
        return
    genes = np.column_stack([an.ix[sel], an.iy[sel]]).ravel()         # the columns of the pairs, TF then target
    jx = 2 * np.arange(sel.size, dtype=np.int64)
    runs = {}
    for h in m.bandwidths:
        block = f"M3.{dsg.bandwidth_token(h)}"

        def variant(h=h):
            run_h = st.run.at_bandwidth(h)
            Xs = X[:, genes]
            fit_h = run_h.fit(Xs)
            return fit_h, naive.m3(run_h, Xs, jx, jx + 1, an.rng(m.name), B=B, fit=fit_h)

        got = out.run(an, block, variant, needs=(STATISTICS,))
        runs[float(h)] = got
        out.emit(an, block, m.name, THETA_P, TEST, sel=sel, lams=lams, h=float(h), side=TWO_SIDED,
                 variant=m.variant, B=B, values=lambda: _null_values(got[1].windows, lams))
    where = {int(p): k for k, p in enumerate(sel)}
    unrelated = np.flatnonzero(np.isin(an.mechanism, [x for x in UNRELATED_CURVES if x in m.mechanisms]))
    for h in sorted({float(x) for x in m.bandwidths} | {H}):
        block = f"{SIZE_FORMULA}.{dsg.bandwidth_token(h)}"
        if _same(h, H):                                 # the main run: the curves and the shuffles of all pairs
            needs, px, py = ("M3",), an.ix[unrelated], an.iy[unrelated]
            source = lambda: (st.fit.m, m3.acf)
        else:
            k = np.array([where[int(p)] for p in unrelated], dtype=np.int64)
            needs, px, py = (f"M3.{dsg.bandwidth_token(h)}",), 2 * k, 2 * k + 1
            source = lambda h=h: (runs[h][0].m, runs[h][1].acf)

        def predict(source=source, px=px, py=py):
            curves, acf_star = source()
            acf = sf.acf(curves)
            return {lam: sf.unrelated_prediction(acf, acf_star, px, py, lam) for lam in lams}

        pred = out.run(an, block, predict, needs=needs)
        out.emit(an, block, SIZE_FORMULA, PRED_SIZE, POINT, sel=unrelated, lams=lams, h=h, curves=sf.UNRELATED,
                 values=lambda: {"estimate": _stack(pred, lams, "size"), "de": _stack(pred, lams, "de"),
                                 "v_tot": _stack(pred, lams, "v_shape"),
                                 "v_null": _stack(pred, lams, "v_shape_star")})
    related = np.flatnonzero(np.isin(an.mechanism, [x for x in RELATED_CURVES if x in m.mechanisms]))
    block = f"{SIZE_FORMULA}.{sf.RELATED}"

    def variances():
        v_tot = np.stack([m6.theta_p[lam].variance[related] for lam in lams], axis=1)
        v_null = np.stack([m3.windows[lam].variance[related] for lam in lams], axis=1)
        return v_tot, v_null

    got = out.run(an, block, variances, needs=("M3", "M6"))
    out.emit(an, block, SIZE_FORMULA, PRED_SIZE, POINT, sel=related, lams=lams, h=H, curves=sf.RELATED,
             values=lambda: {"estimate": sf.predicted_size(0.0, got[0], got[1]),
                             "de": sf.design_effect(got[0], got[1]), "v_tot": got[0], "v_null": got[1]})


def _diagnostics(out: _Rows, an: _Analysis, order: pl.Ordering, ds: dgp.Dataset, lib, X_o, n_lineage: int) -> None:
    """The diagnostics of a dataset in one mode and library (``sim.leadlag_metrics``): the run (cells, cells left
    out, the AUC flag), the donor quantities, Cramer's V of donor x u decile, Spearman(lib, u), the gap, the
    Spearman correlation of u with u*, and the deciles of detection and of R2_t of the ordering genes."""
    put = lambda name, value, note="": out.diagnostic(an, name, value, note)
    put("ordering_ok", float(order.ok), order.status)
    put("n_cells", order.n_total)
    put("n_finite", order.n_finite)
    put("n_excluded", order.n_excluded)
    put("n_nonfinite", order.n_nonfinite)
    if order.kind == pl.DPT:
        put("auc", order.auc)
        put("auc_flag", float(order.auc_flag))
        put("n_components", order.n_components)
        put("components_flag", float(order.components_flag))
        put("n_hvg", order.n_hvg)
    if not order.ok:
        return
    dg = pl.run_diagnostics(order, ds.donor, lib, time=ds.tau if order.kind == pl.ORACLE else None,
                            n_lineage=n_lineage)
    for name in ("n_donors", "d_kish", "top_donor_share", "cramers_v_donor", "spearman_lib_u", "gap"):
        put(name, dg[name])
    put("gap_flag", float(dg["gap_flag"]))
    put("donor_rule_pass", float(dg["donor_rule"]["pass"]))
    put("n_donors_meeting", dg["donor_rule"]["n_donors_meeting"])
    put("min_cells_per_tertile", dg["donor_rule"]["min_cells_per_tertile"])
    put("spearman_u_ustar", _spearman(order.u, ds.u_star))
    n_nonzero = cv.n_nonzero(X_o)
    detection = n_nonzero / float(X_o.shape[0])
    for q, v in zip(DECILES, np.quantile(detection, np.array(DECILES) / 100.0)):
        put(f"ordering_detection_d{q}", v)
    if an.stats is None:
        return
    r2 = an.stats.run.fit(X_o).r2
    have = np.isfinite(r2)
    put("ordering_n_r2t", int(have.sum()))
    put("ordering_screen_share", float(np.mean(cv.evaluable(n_nonzero, X_o.shape[0], r2))))
    values = np.quantile(r2[have], np.array(DECILES) / 100.0) if have.any() else np.full(len(DECILES), np.nan)
    for q, v in zip(DECILES, values):
        put(f"ordering_r2t_d{q}", v)


# ----------------------------------------------------------------------------
# One dataset
# ----------------------------------------------------------------------------


def analyse(context: Context, r: int, *, B=None, timing: bool = False, iaaft_iter: int | None = None,
            ) -> pd.DataFrame:
    """The record rows of replicate ``r`` of the context's design (columns ``COLUMNS``).

    The dataset is generated from its label; for each mode of the design the ordering is made once, and for each
    library of the design the focal genes are analysed along it: the statistics of the run at h = 0.05 at the
    three windows with the screen and the classes, the point estimates that the design lists, and the methods of
    ``design.methods`` for the mode, each with its B and a fresh generator of its stream ``<dataset>.<method>``;
    in the oracle mode of the core also M3 at h = 0.025 and 0.10 and the size-formula predictions.  Then the
    diagnostics of the mode.  Two calls give the same rows except for the seconds of the ``timing`` rows.

    ``B``: draws per method in place of those of the design (an int for every method, or a mapping from the
    method name); ``iaaft_iter``: the iteration cap of M5 in place of ``naive.IAAFT_MAX_ITER`` (both for tests).
    ``timing``: analyse the timing-only dataset ``r`` (stream ``sim.leadlag.<design>.timing<r>``) in place of the
    replicate.
    """
    d = context.design
    out = _Rows(d, r)
    with out.timed("", "", "total"):
        with out.timed("", "", "dataset"):
            ds = context.dataset(r, timing)
            tr = context.pair_truth(ds.pairs)
        streams = dsg.Streams(ds.label)
        ordering_genes = {}
        for mode in d.modes:
            with out.timed(mode, "", "ordering"):
                order, t = ordering(ds, mode)
            names = dsg.estimates(d, mode)
            for library in d.libraries:
                an = _Analysis(d, mode, library, ds, tr, streams)
                lib = ds.library(library)
                with out.timed(mode, library, "expression"):
                    X = evaluation(ds, library)
                    if library not in ordering_genes:
                        ordering_genes[library] = pl.evaluation_expression(ds.Y[:, :ds.n_ordering], lib)
                if order.ok:
                    st = out.run(an, STATISTICS, lambda: pl.run_statistics(order, ds.donor, X, an.ix, an.iy))
                    if st is not None:
                        an.set_statistics(st)
                else:                                   # no ordering: every row of the mode carries the failure
                    reason = order.status if order.status != pl.OK else "too_few_cells"
                    an.failed[STATISTICS] = (FAILED + "ordering", f"ordering: {reason}")
                _estimates(out, an, names, X, lib)
                results = {}
                rows = dsg.methods(d, mode, r)
                for m in rows:
                    if not m.variant:
                        results[m.name] = _method(out, an, m, _draws(m, B), X, lib, t, names, iaaft_iter)
                for m in rows:
                    if m.variant == dsg.SIZE_FORMULA:
                        _size_formula(out, an, m, _draws(m, B), X, results.get("M3"), results.get("M6"))
                with out.timed(mode, library, DIAGNOSTICS):
                    _diagnostics(out, an, order, ds, lib, ordering_genes[library], int(context.lineage.N_L))
    return out.frame()


def timings(rows: pd.DataFrame) -> pd.DataFrame:
    """The wall seconds of the blocks of analysed datasets: the ``timing`` rows as a table with the columns
    replicate, mode, library, block and seconds."""
    t = rows.loc[rows["method"] == TIMING, ["replicate", "mode", "library", "quantity", "seconds"]]
    return t.rename(columns={"quantity": "block"}).reset_index(drop=True)
