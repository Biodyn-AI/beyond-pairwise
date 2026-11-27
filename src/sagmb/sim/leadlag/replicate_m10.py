"""The global-test design of the lead-lag simulation on one dataset, as record rows for ``sagmb.sim.store``.

Keys followed:

* ``sim.leadlag_m10``: controls (m = 3), decoys (r = 3), the matching ladder and T from the dataset's estimated
  one-gene quantities on its u, after the screen; matched sets and decoys drawn once per dataset and mode (suffixes
  ``.match`` and ``.decoy``) and used at every window; M10, M10_TF and M10_pair with Besag-Clifford stopping
  (h = 20, B_max = 1,999; ``.perm.<method>``), M10u (200 sets; ``.m10u``), the pigeonhole interval (B = 500;
  ``.pigeonhole``) and the target-only bootstrap interval (B = 500; ``.targetboot``); the modes gene-split and
  oracle; what its metrics need: the decisions at 0.05 and at ``shared.alpha`` / 2, the DiD truth of the dataset
  and its coverage, T, Theta_TF and Theta_decoy, and the evaluable share of pairs;
* ``sim.leadlag_methods``: every statistic at each window in {0.05, 0.10, 0.20} from the same curves; class,
  half-rise position, matched sets and decoys once per dataset from its full-data lattice curves; the screen of
  ``leadlag.evaluability_screen`` on the dataset's own u (u* in the oracle mode);
* ``sim.leadlag_pseudotime_modes``: the oracle ordering (the quantile time of u*) and the gene-split ordering (the
  DPT protocol on the simulated ordering genes, with the pseudo-states of the dataset);
* ``leadlag.matching``, ``leadlag.control_pools``: the reference set is every evaluated gene (TFs, targets, pool
  genes) that passes the screen in the mode, TFs included; the excluded targets of a TF are its targets in the
  simulated graph; the matching variables are detection, mean log expression, R2_t, monotonicity class and
  half-rise bin of the gene on the mode's u;
* ``leadlag.m10``: contributions, T, the permutations, the intervals (``sagmb.leadlag.m10``);
* ``sim.leadlag_truth``: the DiD truth is T computed from the primary truth curves with the dataset's pairs,
  matched sets, decoys and orientations (:func:`did_truth`); coverage is judged against it;
* ``sim.leadlag_switch_inputs``, ``leadlag.lambda_rule``: the M10 decision and a failure status per dataset and
  window in the gene-split mode (the rows of method ``M10``).

:func:`analyse` regenerates a dataset from its label (``sagmb.sim.leadlag.m10design``), runs each mode and returns
the rows.  In a mode: the ordering; the curves of the evaluated genes at h = 0.05 (``pipeline.run_statistics``);
the one-gene quantities and the screen (:func:`gene_table`); the matching of the screened pairs; the contributions
at the three windows; the DiD truth; then each test and interval from the generator of its own label.

Record layout.  ``(replicate, method, unit)`` is unique; every row has ``design`` ('m10') and ``cell`` (the name
of the keys).

* Rows of the methods ``M10``, ``M10_TF``, ``M10_pair``, ``M10u``, ``pigeonhole`` and ``targetboot``: one per mode
  and window, unit ``<mode>.<L005|L010|L020>``, with ``mode``, ``window``, ``statistic`` (what ``estimate``
  holds: T, Theta_TF or S), ``truth`` (the DiD truth of that statistic; none for S) and ``B``.  Tests:
  ``p_value``, ``decision`` (p <= 0.05), ``decision_holm`` (p <= 0.025), ``n_draws`` (draws read), ``exceed``,
  ``stopped``, ``exact``; M10u also ``centre`` and ``n_undefined_sets``.  Intervals: ``lower``, ``upper`` (of T),
  ``se`` (the SD of the resampled T), ``decision`` (1 when 0 lies outside the interval), ``covers`` and
  ``not_covered`` (of the DiD truth; missing without a truth), the limits and the coverage of Theta_TF and
  Theta_decoy with those names as suffixes, ``n_draws``, ``n_redrawn``.  On every method row of the mode and
  window: ``T``, ``T_tfw``, ``Theta_TF``, ``Theta_decoy``, their DiD truths ``truth_T``, ``truth_T_tfw``,
  ``truth_Theta_TF``, ``truth_Theta_decoy``, and the pair counts ``n_pairs`` (the graph), ``n_fail_tf``,
  ``n_fail_target``, ``n_fail_both`` (pairs that the screen removed, by the gene that fails), ``n_screened``,
  ``evaluable_share`` (= n_screened / n_pairs), ``n_no_control``, ``n_no_decoy``, ``n_no_control_no_decoy``,
  ``n_matched``, ``n_undefined`` (a value undefined at the window), ``J``, ``n_tfs_J`` and ``n_targets_J``
  (distinct TFs and targets of the J pairs).
* One row of the method ``diagnostics`` per mode, unit ``<mode>``: the dataset's sizes, the ordering's status and
  flags, the cells left out, the screen by role, the levels and counts of the matching, and ``seconds``.
* Rows of the method ``timing``, unit the block, with ``mode`` ('' for a block of the dataset), ``quantity`` (the
  block without its mode) and ``seconds`` (the only values that differ between two calls, with ``seconds`` of
  the diagnostics rows).

Status words: ``decided``; ``failed: ordering`` (the mode's ordering gave no curves; every row of the mode);
``no pair`` (no pair in the statistic: none passes the screen, or none is left at the window); ``no pool gene``
(M10u: no pool gene passes the screen); ``not finite`` (a p-value or a limit is not finite although J > 0);
``failed: <ErrorName>`` (a block raised for its data; the block and the message are in ``note``).  Every status
but ``decided`` is a failure; ``decision`` is then missing.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from contextlib import contextmanager

import numpy as np
import scipy.sparse as sp
from scipy import stats
from scipy.sparse.linalg import ArpackError

from sagmb import common
from sagmb.leadlag import curves as cv
from sagmb.leadlag import m10, matching
from sagmb.leadlag import pipeline as pl
from sagmb.sim import store
from sagmb.sim.leadlag import design as dsg
from sagmb.sim.leadlag import dgp, m10design, truth

DESIGN = m10design.DESIGN
MODES = dsg.design(DESIGN).modes                        # oracle, gene-split
WINDOWS = tuple(float(lam) for lam in m10.LAMBDAS)      # 0.05, 0.1, 0.2
ALPHA = m10.ALPHA                                       # shared.alpha
HOLM = ALPHA / 2                                        # the Holm level of the smaller of two lineage p-values
PERMUTATION = {"M10": ("T", "gene"), "M10_TF": ("Theta_TF", "gene"), "M10_pair": ("Theta_TF", "pair")}
UNMATCHED, PIGEONHOLE, TARGETBOOT = "M10u", "pigeonhole", "targetboot"
INTERVALS = {PIGEONHOLE: m10.pigeonhole_interval, TARGETBOOT: m10.target_bootstrap_interval}
METHODS = tuple(PERMUTATION) + (UNMATCHED,) + tuple(INTERVALS)
STATISTIC = {**{k: v[0] for k, v in PERMUTATION.items()}, UNMATCHED: "S", PIGEONHOLE: "T", TARGETBOOT: "T"}
DIAGNOSTICS, TIMING = "diagnostics", "timing"
DECIDED = store.DECIDED
NO_PAIR, NO_POOL_GENE, NOT_FINITE = "no pair", "no pool gene", "not finite"
FAILED = "failed: "                                     # + the name of the error that a block raised
NO_ORDERING = FAILED + "ordering"                       # the mode has no ordering to fit curves on
# what a block raises for its own data: a singular local design, an eigen-solver that does not converge, ...
DATA_ERRORS = (ValueError, ArithmeticError, np.linalg.LinAlgError, ArpackError)
SECONDARY = ("Theta_TF", "Theta_decoy")                 # the descriptive statistics that share the resamples of T


def unit(mode: str, lam: float) -> str:
    """The unit of a method row: ``<mode>.<window token>``, for example ``gene-split.L010``."""
    return f"{mode}.{dsg.window_token(lam)}"


def gene_ids(n: int) -> np.ndarray:
    """Ids of the evaluated genes of a dataset: 'g' and the position in the evaluated block in five digits, so
    that the order of the ids, which breaks every tie of the matching, is the column order (TFs, targets, pool
    genes)."""
    return np.char.add("g", np.char.zfill(np.arange(int(n)).astype(str), 5))


# ----------------------------------------------------------------------------
# One-gene quantities, the screen, the matching, the truth
# ----------------------------------------------------------------------------


def orderings(ds: m10design.Dataset) -> dict[str, Callable[[], pl.Ordering]]:
    """mode -> a function that makes the full-data ordering of the dataset in that mode: the quantile time of u*
    (oracle), or the DPT protocol on the ordering expression of the ordering genes with the dataset's pseudo-state
    masks (gene-split; ``pipeline.DPTOrderings``)."""
    def gene_split() -> pl.Ordering:
        x, lib = pl.ordering_expression(ds.Y[:, :ds.n_ordering])
        return pl.DPTOrderings(x, lib, ds.root, ds.terminal).full()

    return {dsg.ORACLE: lambda: pl.oracle_ordering(ds.u_star), dsg.GENE_SPLIT: gene_split}


def gene_table(st: pl.RunStats, X, is_tf) -> dict[str, np.ndarray]:
    """The one-gene quantities of every evaluated gene on one ordering, under the column names that
    ``leadlag.matching`` reads, each (genes,): the id, the TF flag, the detection (cells with a nonzero count
    over the cells of the dataset), the mean of x = log1p(1e4 Y / lib) over the cells of the dataset, the
    donor-adjusted R2_t at h = 0.05, the monotonicity class and the half-rise position of the lattice curve and
    whether the curve has a net change; and ``screened``, the outcome of ``leadlag.evaluability_screen``."""
    if sp.issparse(X):                                   # summed in double precision, whatever the type of X
        mean = np.bincount(X.tocsr().indices, weights=X.tocsr().data, minlength=X.shape[1]) / X.shape[0]
    else:
        mean = np.asarray(X, dtype=float).mean(axis=0)
    return {matching.COL_ID: gene_ids(X.shape[1]), matching.COL_TF: np.asarray(is_tf, dtype=bool),
            matching.COL_DETECTION: st.n_nonzero / st.n_detection_cells, matching.COL_MEAN: mean,
            matching.COL_R2: st.r2_t, matching.COL_CLASS: st.cls, matching.COL_Q: st.q,
            matching.COL_NET: cv.net_change(st.fit.m), "screened": st.screened}


def excluded_targets(graph: m10design.Graph, ids: np.ndarray) -> dict[str, np.ndarray]:
    """TF id -> the ids of its targets in the simulated graph: the genes that the pools of ``leadlag.matching``
    leave out for that TF (``ids``: the ids of the evaluated genes, TFs first, then the targets)."""
    start, target = graph.targets_of()
    return {str(ids[a]): ids[graph.n_tfs + target[start[a]:start[a + 1]]] for a in range(graph.n_tfs)}


def match_sets(table: Mapping[str, np.ndarray], ds: m10design.Dataset, rng_controls: np.random.Generator,
               rng_decoys: np.random.Generator) -> tuple[matching.Matching, np.ndarray, np.ndarray]:
    """Controls and decoys of a dataset on one ordering: ``(matching, rows, pairs)``.

    The reference set is the screened genes of ``table`` (``rows``: their positions among the evaluated genes,
    which are the curve columns of the rows of the matching table); the analysed pairs are the pairs of the graph
    with both genes screened (``pairs`` (J,) bool, over the pairs of the graph); a TF's excluded targets are its
    targets in the graph; m = 3 controls and r = 3 decoys.
    """
    screened = table["screened"]
    rows = np.flatnonzero(screened)
    pairs = screened[ds.pair_tf] & screened[ds.pair_target]
    ids = table[matching.COL_ID]
    reference = {k: v[rows] for k, v in table.items() if k != "screened"}
    found = matching.match(reference, ids[ds.pair_tf[pairs]], ids[ds.pair_target[pairs]],
                           excluded_targets(ds.graph, ids), rng_controls, rng_decoys, m=dsg.M10_CONTROLS,
                           r=dsg.M10_DECOYS)
    return found, rows, pairs


def did_truth(con: Mapping[float, m10.Contributions], m_true) -> dict[float, m10.Contributions]:
    """The DiD truth of a dataset at every window of ``con`` (``sim.leadlag_truth``): the contributions with the
    pairs, matched sets, decoys and orientations of the dataset and the unoriented asymmetries A* of the primary
    truth curves ``m_true`` (2001, evaluated genes; 0 for a combination with a constant truth curve).  ``T``,
    ``Theta_TF`` and ``Theta_decoy`` of the result are the truths; NaN at a window without a pair."""
    lams = tuple(con)
    lay = con[lams[0]].layout
    a = truth.asymmetry(m_true, lay.ix, lay.iy, lams) if lay.ix.size else np.zeros((0, len(lams)))
    return {lam: m10.with_asymmetry(con[lam], a[:, i]) for i, lam in enumerate(lams)}


# ----------------------------------------------------------------------------
# Rows
# ----------------------------------------------------------------------------


class Lost(Exception):
    """A block that gave nothing: the status and the note of the rows that rest on it, and what is known of
    them."""

    def __init__(self, status: str, note: str, columns: dict | None = None):
        super().__init__(note)
        self.status, self.note, self.columns = status, note, dict(columns or {})

    def row(self) -> dict:
        return {**self.columns, "status": self.status, "note": self.note}


def _guard(block: str, fn: Callable):
    """``fn()``; an error that a block raises for its data becomes the failure of the rows that rest on it."""
    try:
        return fn()
    except DATA_ERRORS as err:
        raise Lost(FAILED + type(err).__name__, f"{block}: {err}") from err


def _plain(value):
    """A numpy scalar as a Python number, a bool as 0 or 1."""
    if isinstance(value, np.generic):
        value = value.item()
    return int(value) if isinstance(value, bool) else value


class _Rows:
    """The rows of one dataset and the wall time of its blocks."""

    def __init__(self, r: int, cell: dsg.M10Cell) -> None:
        self.r, self.cell = int(r), cell.key_name
        self.rows: list[dict] = []
        self.seconds: dict[str, float] = {}

    def add(self, method: str, unit_: str, **columns) -> None:
        row = {"replicate": self.r, "method": method, "unit": unit_, "status": columns.pop("status", DECIDED),
               "design": DESIGN, "cell": self.cell}
        row.update({name: _plain(value) for name, value in columns.items()})
        self.rows.append(row)

    @contextmanager
    def timed(self, block: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[block] = self.seconds.get(block, 0.0) + time.perf_counter() - start


def _finite(*values) -> bool:
    return all(math.isfinite(float(v)) for v in values)


def tested_columns(res: m10.Result, n_pairs: int) -> dict:
    """The columns of a test at one window: the statistic and its p-value, the decisions at 0.05 and at 0.025
    (p <= level), the draws read and the exceedances among them; ``status``.  M10u also has ``centre`` (the mean of
    S over the sets) and ``n_undefined_sets``; both are NaN on a row without a pair, where no set has a value."""
    cols = {"estimate": res.stat, "p_value": res.p, "n_draws": res.draws, "exceed": res.exceed,
            "stopped": bool(res.stopped), "exact": bool(res.exact)}
    if res.statistic.startswith("S"):
        cols.update(centre=res.centre, n_undefined_sets=res.n_undefined)
    if n_pairs == 0:
        if "centre" in cols:                            # no set was formed: neither a mean nor a count
            cols.update(centre=math.nan, n_undefined_sets=math.nan)
        return {**cols, "status": NO_PAIR, "note": "no pair in the statistic at this window"}
    if not _finite(res.stat, res.p):
        return {**cols, "status": NOT_FINITE}
    return {**cols, "status": DECIDED, "decision": int(res.reject(ALPHA)), "decision_holm": int(res.reject(HOLM))}


def interval_columns(found: Mapping[str, m10.Interval], true: "m10.Contributions | Lost", n_pairs: int) -> dict:
    """The columns of a bootstrap interval at one window: the limits of T (``lower``, ``upper``) and of Theta_TF
    and Theta_decoy, the SD of the resampled T (``se``), the resamples and those drawn again; ``decision`` = 1
    when 0 lies outside the interval of T; ``covers`` and ``not_covered``: whether each interval holds its DiD
    truth (``true``: the truth, or the failure of its computation, whose message goes to ``note``; no coverage
    without a finite truth); ``status``."""
    t = found["T"]
    cols = {"estimate": t.estimate, "lower": t.lo, "upper": t.hi, "n_draws": int(t.draws.size),
            "n_redrawn": t.n_redrawn, "se": float(np.std(t.draws, ddof=1)) if t.draws.size > 1 else math.nan}
    for name in SECONDARY:
        cols.update({f"lower_{name}": found[name].lo, f"upper_{name}": found[name].hi})
    if n_pairs == 0:
        return {**cols, "status": NO_PAIR, "note": "no pair in the statistic at this window"}
    if not _finite(t.lo, t.hi):
        return {**cols, "status": NOT_FINITE}
    cols.update(status=DECIDED, decision=int(not t.covers(0.0)))
    if isinstance(true, Lost):
        return {**cols, "note": true.note}
    for name, suffix in (("T", ""),) + tuple((x, f"_{x}") for x in SECONDARY):
        value = true.statistic(name)
        if _finite(value):
            cols.update({f"covers{suffix}": found[name].covers(value), f"not_covered{suffix}":
                         not found[name].covers(value)})
    return cols


def window_columns(con: m10.Contributions, true: "m10.Contributions | Lost", screen: Mapping) -> dict:
    """What every method row of a mode and window carries: the pair counts (``screen``: those of the screen; then
    the pairs without a control or a decoy, the pairs with an undefined value at the window and J), the estimates
    T, T_tfw, Theta_TF and Theta_decoy, and their DiD truths (NaN when their computation failed)."""
    s = con.summary()
    out = dict(screen)
    out.update(n_no_control=s["n_pairs_no_control"], n_no_decoy=s["n_pairs_no_decoy"],
               n_no_control_no_decoy=s["n_pairs_no_control_no_decoy"], n_matched=s["n_pairs_matched"],
               n_undefined=s["n_pairs_undefined"], J=s["J"], n_tfs_J=s["n_tfs"], n_targets_J=s["n_targets"])
    out.update({name: s[name] for name in m10.STATISTICS})
    known = not isinstance(true, Lost)
    out.update({f"truth_{name}": true.statistic(name) if known else math.nan for name in m10.STATISTICS})
    return out


def method_columns(method: str, mode: str, lam: float) -> dict:
    """What names a method row, whatever its status: ``mode``, ``window``, ``statistic`` (what ``estimate``
    holds) and ``B`` (the draws of the method: B_max, the sets of M10u, the resamples of an interval)."""
    return {"mode": mode, "window": float(lam), "statistic": STATISTIC[method],
            "B": dsg.method(DESIGN, mode, method).B}


def dataset_columns(des: m10design.M10Design, ds: m10design.Dataset) -> dict:
    """Sizes of a dataset for its diagnostics rows: cells, genes by role, pairs, and the targets and pool genes
    whose parameter set is flat (b = 0: such a gene has no trend to estimate)."""
    plan = ds.plan
    return {"n_cells": ds.n, "n_ordering": ds.n_ordering, "n_tf": ds.graph.n_tfs, "n_target": ds.graph.n_targets,
            "n_pool": int(plan.pool_set.size), "n_pairs": ds.graph.n_pairs,
            "n_target_flat": int(des.pool(plan.target_pool).flat[plan.target_set].sum()),
            "n_pool_flat": int(des.genes.flat[plan.pool_set].sum())}


def ordering_columns(o: pl.Ordering, ds: m10design.Dataset) -> dict:
    """The status and flags of an ordering: cells with a u, cells left out (no ordering library; a non-finite
    DPT), the AUC and component flags of the DPT run, and against the truth of the simulation the Spearman
    correlation of u with u* and Cramer's V of donor x decile of u, both over the cells with a u."""
    fin = o.finite
    enough = int(fin.sum()) >= 3
    return {"ordering_status": o.status, "n_finite": o.n_finite, "n_excluded": o.n_excluded,
            "n_nonfinite": o.n_nonfinite, "auc": o.auc, "auc_flag": bool(o.auc_flag), "n_components": o.n_components,
            "components_flag": bool(o.components_flag), "n_hvg": o.n_hvg,
            "spearman_u_star": float(stats.spearmanr(o.u[fin], ds.u_star[fin])[0]) if enough else math.nan,
            "cramers_v_donor": dgp.cramers_v(ds.donor[fin], o.u[fin], ds.donors) if enough else math.nan}


def screen_columns(ds: m10design.Dataset, screened: np.ndarray) -> dict:
    """The genes that pass the screen, by role, and the size of the reference set."""
    roles = ds.evaluated_roles
    return {"n_tf_screened": int(screened[roles == dgp.ROLE_TF].sum()),
            "n_target_screened": int(screened[roles == dgp.ROLE_TARGET].sum()),
            "n_pool_screened": int(screened[roles == dgp.ROLE_POOL].sum()), "n_reference": int(screened.sum())}


def matching_columns(found: matching.Matching) -> dict:
    """The matching of a dataset on one ordering: the targets and the TFs at each level of the ladder
    (``target_level0`` ... ``tf_level3``) and the counts of ``matching.match`` for the two sides, with ``match_``
    in the place of ``n_`` (units, shortfalls, units without a matched gene, units with fewer than 5 pool genes at
    level 0, distinct matched genes, genes matched to more than one unit, the largest reuse)."""
    out = {}
    for side, name in (("targets", "target"), ("tfs", "tf")):
        out.update({f"{name}_level{k}": int(v) for k, v in enumerate(found.levels[side])})
    for key, value in found.counts.items():
        if "targets" in key or "tfs" in key or "control_" in key or "decoy_" in key:
            if "pairs" not in key:
                out["match_" + key.removeprefix("n_")] = int(value)
    return out


# ----------------------------------------------------------------------------
# One mode, one dataset
# ----------------------------------------------------------------------------


def _mode_results(out: _Rows, ds: m10design.Dataset, mode: str, X, ordering: Callable[[], pl.Ordering],
                  streams: dsg.Streams, diag: dict) -> tuple[dict, dict]:
    """The analysis of one mode: ``(common, own)`` with ``common[lam]`` the columns of every method row of the
    window and ``own[(method, lam)]`` those of the method.  ``diag`` is filled on the way.  Raises :class:`Lost`
    when a block that every row rests on gave nothing."""
    with out.timed(f"{mode}.ordering"):
        o = _guard("ordering", ordering)
    diag.update(ordering_columns(o, ds))
    if not o.ok:
        raise Lost(NO_ORDERING, f"ordering: {o.status if o.status != pl.OK else 'fewer than 3 cells with a u'}")
    with out.timed(f"{mode}.curves"):
        st = _guard("curves", lambda: pl.run_statistics(o, ds.donor, X, ds.pair_tf, ds.pair_target, h=dsg.H,
                                                        spearman=False))
        table = gene_table(st, X, ds.evaluated_roles == dgp.ROLE_TF)
    screened = table["screened"]
    tf_ok, target_ok = screened[ds.pair_tf], screened[ds.pair_target]
    screen = {"n_pairs": ds.graph.n_pairs, "n_fail_tf": int((~tf_ok & target_ok).sum()),
              "n_fail_target": int((tf_ok & ~target_ok).sum()), "n_fail_both": int((~tf_ok & ~target_ok).sum()),
              "n_screened": int((tf_ok & target_ok).sum()), "evaluable_share": float((tf_ok & target_ok).mean())}
    diag.update(screen_columns(ds, screened))
    if screen["n_screened"] == 0:
        raise Lost(NO_PAIR, "no pair passes the screen", {**screen, "J": 0})
    with out.timed(f"{mode}.matching"):
        found, rows, _ = _guard("matching", lambda: match_sets(table, ds, common.rng(streams.m10("match")),
                                                               common.rng(streams.m10("decoy"))))
    diag.update(matching_columns(found))
    with out.timed(f"{mode}.contributions"):
        con = _guard("contributions", lambda: m10.contributions(st.fit.m, found, WINDOWS, gene_col=rows))
    with out.timed(f"{mode}.truth"):
        try:
            true = did_truth(con, ds.truth)
        except DATA_ERRORS as err:
            true = dict.fromkeys(WINDOWS, Lost(FAILED + type(err).__name__, f"truth: {err}"))
    common_cols = {lam: window_columns(con[lam], true[lam], screen) for lam in WINDOWS}

    def run(method: str, fn: Callable):
        with out.timed(f"{mode}.{method}"):
            try:
                return fn()
            except DATA_ERRORS as err:
                return Lost(FAILED + type(err).__name__, f"{method}: {err}")

    own: dict = {}

    def fill(method: str, res, columns: Callable) -> None:
        for lam in WINDOWS:
            own[(method, lam)] = res.row() if isinstance(res, Lost) else columns(res[lam], lam)

    for method, (statistic, by) in PERMUTATION.items():
        res = run(method, lambda: m10.permutation_test(con, common.rng(streams.perm(method)), statistic, unit=by,
                                                       B=dsg.M10_B_MAX, h=dsg.M10_H))
        fill(method, res, lambda at, lam: tested_columns(at[statistic], con[lam].J))
    pool = np.flatnonzero(screened & (ds.evaluated_roles == dgp.ROLE_POOL))
    if pool.size:
        res = run(UNMATCHED, lambda: m10.m10u(st.fit.m, con, pool, common.rng(streams.m10("m10u")), dsg.M10U_SETS))
    else:
        res = Lost(NO_POOL_GENE, "no pool gene passes the screen")
    fill(UNMATCHED, res, lambda at, lam: tested_columns(at, con[lam].J))
    for method, interval in INTERVALS.items():
        res = run(method, lambda: interval(con, common.rng(streams.m10(method)), dsg.M10_BOOT))
        fill(method, res, lambda at, lam: interval_columns(at, true[lam], con[lam].J))
    return common_cols, own


def _mode(out: _Rows, des: m10design.M10Design, ds: m10design.Dataset, mode: str, X,
          ordering: Callable[[], pl.Ordering], streams: dsg.Streams) -> None:
    """The rows of one mode: 18 method rows (6 methods x 3 windows) and its diagnostics row, whatever failed."""
    start = time.perf_counter()
    diag = dataset_columns(des, ds)
    lost = None
    try:
        common_cols, own = _mode_results(out, ds, mode, X, ordering, streams, diag)
    except Lost as err:
        lost = err
    for method in METHODS:
        for lam in WINDOWS:
            cols = lost.row() if lost is not None else {**common_cols[lam], **own[(method, lam)]}
            if "truth_T" in cols and method != UNMATCHED:
                cols["truth"] = cols["truth_" + STATISTIC[method]]
            out.add(method, unit(mode, lam), **method_columns(method, mode, lam), **cols)
    failure = {} if lost is None else {"status": lost.status, "note": lost.note}
    out.add(DIAGNOSTICS, mode, mode=mode, **diag, **failure, seconds=time.perf_counter() - start)


def analyse(cell, r: int, params: m10design.M10Design, inputs, *, label: str | None = None,
            n: int | None = None) -> list[dict]:
    """The record rows of replicate ``r`` of a cell of the global-test design (module docstring: the layout).

    ``cell``: a ``design.M10Cell`` or its name (stored or of the keys).  ``params``: the design with its pools,
    graph and truth curves (``m10design.load`` or ``m10design.build``).  ``inputs``: the inputs of the simulation
    or the lineage of the design.  ``label``: another dataset label (a timing-only dataset:
    ``design.timing_label('m10', 0, cell)``); ``n``: another number of cells (tests).  The rows depend on the
    labels only: the same call gives the same rows in any process, except the seconds.
    """
    total = time.perf_counter()
    c = cell if isinstance(cell, dsg.M10Cell) else dsg.m10_cell(cell)
    out = _Rows(r, c)
    with out.timed("generate"):
        ds = m10design.dataset(params, c, r, inputs, label=label, n=n)
    streams = dsg.Streams(ds.label)
    with out.timed("expression"):
        X = pl.evaluation_expression(ds.Y[:, ds.n_ordering:], ds.lib)
    make = orderings(ds)
    for mode in MODES:
        _mode(out, params, ds, mode, X, make[mode], streams)
    out.seconds["total"] = time.perf_counter() - total
    for block, seconds in out.seconds.items():
        mode, _, name = block.rpartition(".")
        out.add(TIMING, block, mode=mode, quantity=name, seconds=seconds)
    return out.rows
