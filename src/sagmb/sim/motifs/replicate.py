"""One replicate dataset of a C3 design cell, analysed by every method row that the design plans for it, and the
PIT pilot of a cell.

:func:`analyse` generates replicate ``r`` of a cell from its stream labels, runs the blocks of
``sagmb.motifs.pipeline`` that ``design.reps(cell, method)`` gives for this ``r`` and returns the record rows of
``sagmb.sim.store`` (one row per replicate, method and unit).  :func:`pilot` runs the PIT acceptance pilot of a
cell on its timing-only dataset ``timing0`` and returns a plain dict; its field ``ranks`` ('pit' or 'exact') is
the ranking method that :func:`analyse` takes for every replicate of the cell.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``):

* ``sim.motifs_methods``: the method list of each arm (below), the Monte Carlo sizes (B = 199 graphs of a graph
  null, the first 39 for the comparison at equal B; B = 39 replicates of N4, N4^W, N4+R, N4+R_noTT and N5; 10 N5
  replicates where N5 serves the oracle only; B_fold = 10), the two-sided Monte Carlo p-values; no setting of a
  cell is chosen from its replicates.
* ``sim.motifs_tier1``, ``sim.motifs_tier2``: the cells; the pilot before the first replicate of a cell, on its
  timing-only dataset (in arm A with the parameter parts of the cell).
* ``motifs.n4`` (6): the pilot at k* and, where the cell has the k member, at min(2k*, 50), at the budgets with
  inner graphs (kappa 10; in arm A 10 and 2.5).
* ``motifs.graph_nulls``: the mixing rule on every dataset at kappa = 10 for each of the four nulls; the length
  it leaves in force for a null holds for every other graph of that null and score of the dataset (N3b at the
  other kappa, the inner graphs of the replicates, the fold graphs).
* ``motifs.jackknife``, ``motifs.labels``, ``motifs.label_oc_rule``, ``motifs.s2_core_rule``,
  ``motifs.b_fold_rule``: the arm-A intervals at df = floor(D_Kish) - 1 and at D - 1 with their labels, v =
  B_fold V_MC and the flags; an interval that is not finite has the status 'not finite', no label and no flag.
* ``motifs.closure_test``, ``sim.motifs_truth``: the closure test with 10 pseudo-donor groups (df = 9) or, in
  arm A, with the donor folds; the d-separation truth of every test and the provenance of every triangle of the
  kappa = 10 network, stored as counts per class of a dataset.
* ``sim.motifs_metrics``: what the tables need from a replicate (sizes two-sided and upper one-sided, estimates,
  the N5 counts of the oracle, provenance, the closure counts, labels and coverage inputs, v).
* ``sim.run_rules`` (ii), (v) and ``shared.mc_interval``: one row per replicate, method and unit with the
  decision, p-value, estimate, SE, df and the status 'decided', 'untestable' or the failure reason; the pilot
  computes no test decision, estimate or label of its dataset.

Method list (the blocks run where ``design.reps`` names the replicate):

* every arm: the dataset, the observed S1 networks at the budgets of the cell, k_hat, k_ct, k* and the provenance
  of the triangles at kappa = 10;
* arms M, PSI, O1, A: N1, N1b, N3 and N3b at kappa = 10 with the mixing rule; N3b at the other budgets of the
  cell (M: reps 0-29; A: every rep); N4 at k* (theta, theta^cal, theta^M at the budgets with inner graphs);
* arm M: N4 at k0 and at the two misspecified k; N4+R and N4+R_noTT; N5 as a test or for the oracle; the two
  score variants under N3b; the closure test;
* arm CLO: the fit at k* and the closure test; arm O1: N4+R and the closure test;
* arm A: the donor jackknife of theta and theta^cal at kappa 10 and 2.5 from one pass over the folds, at k* and,
  where the cell has the row, at min(2k*, 50); S2 with N4^W; N4+R; the closure test on the fold fits of the
  jackknife.

Record layout.  Every row holds ``replicate``, ``method``, ``unit``, ``status`` and ``design_row`` (the method
row of ``design.reps`` that put the row on this replicate; 'all' for a row that every replicate has), then the
columns of its method:

* ``dataset`` (unit ''): the generator record, the constant genes, k_hat, k_ct, k*, the member k, the ranking
  method.
* ``observed`` (``<score>.kap<kkk>``): Tri, T2, T3, M, wedges, the budget and the size-formula expectations.
* ``graph_null`` (``<score>.kap<kkk>.<null>.<tri|m>.b<BBB>``): one Monte Carlo test at B graphs (199 and the
  first 39): ``p_value`` two-sided with ``decision``, ``p_up`` with ``decision_up``, the null mean, SD, ratio,
  c^2, the chain length in force and the log of the mixing rule.
* ``n4`` (``<score>.<role>.kap<kkk>.<theta|theta_cal|theta_m>``): the estimate with the Monte Carlo test of its
  statistic and the record of the fit; ``role`` is 'kstar', 'k0', 'kmis_low', 'kmis_high' or 'kmember'.
* ``n4r`` ('n4r', 'n4r_nott'), ``n5`` ('test', 'oracle').
* ``label`` (``<member>.<score>.kap<kkk>.<theta|theta_cal>``): the jackknife interval, its label at both df,
  the variance components and the fold values; ``member`` is 'primary' or 'kmember'.
* ``closure_test``, ``closure_triangle``, ``closure_share`` and ``provenance``: counts per class.
* ``timing`` (the block): wall seconds.  The seconds are the only values of a replicate that differ between two
  runs.

``status`` is 'decided' when the row has its values (for a test: a decision), 'untestable' for a share without a
triangle, 'not finite' when the statistic, the p-value or the interval is not finite, and 'failed: <error>' when
the block raised a numerical error (the message is in ``note``); a block that rests on a failed block has the
status of that block.  A test row whose estimate is NaN next to a decision (a zero count under a log) is
'decided': the estimate is the failure.  A method failure never stops the replicate; any other exception is an
error of the code and is raised.
"""
from __future__ import annotations

import math
import time
from contextlib import contextmanager
from typing import Callable, Sequence

import numpy as np

from sagmb import common
from sagmb.motifs import closure, graph, jackknife, labels, n4, pipeline, swaps
from sagmb.motifs.streams import Streams, kap
from sagmb.sim.motifs import design, dsep, generator
from sagmb.sim.store import DECIDED, UNTESTABLE

ALPHA = float(common.PRESPECIFIED["shared"]["alpha"])
KAPPA = design.KAPPA_PRIMARY
B_GRAPH = design.B_GRAPH            # graphs of a graph null; fold graphs of the jackknife
B_N4 = design.B_N4                  # replicates of N4, N4^W, N4+R, N4+R_noTT and of the N5 test
B_ORACLE = design.B_ORACLE          # N5 replicates of a dataset where N5 serves the oracle only
B_FOLD = design.B_FOLD              # fold replicates: the first B_FOLD full-data draws, which are kept
GROUPS = design.CLOSURE_GROUPS      # pseudo-donor groups of the closure test of a dataset without donors
PILOT_J = design.PILOT_J

ALL = "all"                                             # design_row of a row that every replicate has
NOT_FINITE = labels.NOT_FINITE
FAILED = "failed: "                                     # status of a block that raised: FAILED + the error name
N4_STATISTICS = ("theta", "theta_cal", "theta_m")
ROLES = ("kstar", "k0", "kmis_low", "kmis_high", "kmember")
MEMBERS = ("primary", "kmember")
GIVEN = ("F", "Fw")                                     # conditioning set of a closure test: F, or F and w
CLOSURE_SHARES = closure.SHARE_GROUPS                   # units of closure_share: all, two_tf, three_tf
# a ValueError that a method raises for its own data (anything else under ValueError is an error of the code)
DATA_MESSAGES = ("the residual graph has no edge", "no block with at least 10 cells")
FIT_COLUMNS = {"fit_iterations": "iterations", "fit_converged": "converged", "n_heywood": "n_heywood",
               "n_nonpositive": "n_nonpositive", "n_scaled": "n_scaled", "n_pi_clipped": "n_pi_clipped",
               "n_constant": "n_constant", "n_lower_clip": "n_lower_clip"}

_PARAMS: dict = {}                  # arm A: the parameter parts of a cell, one draw per cell, kept per process


# ----------------------------------------------------------------------------
# Rows, blocks and failures
# ----------------------------------------------------------------------------


def is_method_failure(err: BaseException) -> bool:
    """Whether an exception is a failure of a method on its data (a row with a failure status) and not an error
    of the code: the numerical errors of a fit, or a ValueError with one of ``DATA_MESSAGES``."""
    if isinstance(err, pipeline.FIT_FAILURES):
        return True
    return isinstance(err, ValueError) and any(text in str(err) for text in DATA_MESSAGES)


def _plain(value):
    """A numpy scalar as a Python number, a bool as 0 or 1."""
    if isinstance(value, np.generic):
        value = value.item()
    return int(value) if isinstance(value, bool) else value


class _Rows:
    """The rows of one replicate, the wall time of its blocks and the failure of each block that failed
    (``failed[block] = (status, note)``)."""

    def __init__(self, r: int) -> None:
        self.r = int(r)
        self.rows: list[dict] = []
        self.seconds: dict[str, float] = {}
        self.failed: dict[str, tuple[str, str]] = {}

    def add(self, method: str, unit: str, design_row: str, status: str = DECIDED, **columns) -> None:
        row = {"replicate": self.r, "method": method, "unit": unit, "status": status, "design_row": design_row}
        row.update({name: _plain(value) for name, value in columns.items()})
        self.rows.append(row)

    def lost(self, block: str, method: str, unit: str, design_row: str, **columns) -> None:
        """A planned row of a block that failed: the status of the failure, its message in ``note``."""
        status, note = self.failed[block]
        self.add(method, unit, design_row, status, note=note, **columns)

    @contextmanager
    def timed(self, block: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[block] = self.seconds.get(block, 0.0) + time.perf_counter() - start

    def run(self, block: str, fn: Callable, needs: Sequence[str] = (), timer: str | None = None):
        """``fn()``, timed under ``timer`` (default: ``block``).  None when a block of ``needs`` failed (this
        block then has its failure) or when ``fn`` raises a method failure (:func:`is_method_failure`); other
        exceptions pass."""
        for need in needs:
            if need in self.failed:
                self.failed[block] = self.failed[need]
                return None
        with self.timed(timer or block):
            try:
                return fn()
            except (*pipeline.FIT_FAILURES, ValueError) as err:
                if not is_method_failure(err):
                    raise
                self.failed[block] = (FAILED + type(err).__name__, f"{block}: {err}")
                return None


def _reject(p: float):
    """The decision of a test at ``ALPHA``: 1 if p <= alpha, else 0; None without a finite p.  (1 + b) / (B + 1)
    with B + 1 a multiple of 40 can equal alpha, so the comparison allows for rounding."""
    return None if not math.isfinite(p) else int(p <= ALPHA + 1e-12)


def _test(p) -> dict:
    """The columns of a Monte Carlo test from its ``pipeline.PValues``: the two-sided p with its decision, the
    upper and lower one-sided p and the upper one-sided decision; ``status``."""
    if p is None or not math.isfinite(p.two):
        return {"status": NOT_FINITE, "p_value": math.nan, "decision": None, "p_up": math.nan, "p_low": math.nan,
                "decision_up": None}
    return {"status": DECIDED, "p_value": p.two, "decision": _reject(p.two), "p_up": p.up, "p_low": p.low,
            "decision_up": _reject(p.up)}


def _mc(obs: float, values) -> pipeline.PValues:
    """Monte Carlo p-values of ``obs`` against ``values`` (``swaps.mc_p``); NaN when a value is not finite."""
    v = np.asarray(values, dtype=np.float64).ravel()
    if not (v.size and math.isfinite(float(obs)) and bool(np.all(np.isfinite(v)))):
        return pipeline.PValues(math.nan, math.nan, math.nan)
    return pipeline.PValues(*swaps.mc_p(float(obs), v))


def _moments(values) -> tuple[float, float]:
    """Mean and SD (divisor one less than the number) of an array; NaN where there is none."""
    v = np.asarray(values, dtype=np.float64).ravel()
    if not v.size:
        return math.nan, math.nan
    with np.errstate(invalid="ignore"):
        return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else math.nan


def _ratio(a: float, b: float) -> float:
    return float(a) / float(b) if b and math.isfinite(b) else math.nan


def _fit(info) -> dict:
    """The record of a fit (``n4.Model.info``) as columns."""
    return {column: int(info[name]) for column, name in FIT_COLUMNS.items()}


def _folds(fits) -> dict:
    """The record of the fold fits of a jackknife or of the closure folds as columns."""
    ok = np.array([e is None for e in fits["error"]], dtype=bool)
    out = {"n_fold_failed": int(np.count_nonzero(~ok)), "fold_iterations_max": math.nan,
           "fold_not_converged": math.nan, "fold_heywood_max": math.nan}
    if ok.any():
        out.update(fold_iterations_max=int(fits["iterations"][ok].max()),
                   fold_not_converged=int(np.count_nonzero(fits["converged"][ok] == 0)),
                   fold_heywood_max=int(fits["n_heywood"][ok].max()))
    return out


# ----------------------------------------------------------------------------
# The dataset
# ----------------------------------------------------------------------------


def _parameters(cell, parts, inputs) -> generator.Params:
    """The parameter parts of a dataset.  Arm A draws them once per cell (``sim.motifs_streams``): they are kept
    per process under the cell and the labels of the six parameter parts, and are those of a fresh draw."""
    if cell.arm != "A":
        return generator.parameters(cell, parts, inputs)
    key = (cell, tuple(getattr(parts, part) for part in design.PARAMETER_PARTS))
    hit = _PARAMS.get(key)
    if hit is None or hit[0] is not inputs:
        hit = _PARAMS[key] = (inputs, generator.parameters(cell, parts, inputs))
    return hit[1]


def _dataset_row(out: _Rows, cell, params, data, obs, kv, ranks: str) -> None:
    info, drawn = params.info, data.info
    columns = {"n": data.X.shape[0], "p": cell.p, "n_tf": cell.n_tf, "ranks": ranks, "n_const": obs.n_const,
               "F": info["F"], "Fbar_0": info["Fbar_0"], "phi_hat": info["phi_hat"], "phi_short": info["short"],
               "n_tt": info["n_tt"], "n_tn": info["n_tn"], "n_mutual": info["n_mutual"],
               "psi_c": math.nan if info["c"] is None else info["c"], "psi_c_zero": info["c_zero"],
               "zero_cells": drawn["zero_cells"], "alpha_low": drawn["alpha_low"],
               "alpha_high": drawn["alpha_high"]}
    if data.donor is not None:
        counts = np.bincount(data.donor)
        columns.update(D=int(np.count_nonzero(counts)), d_kish=float(jackknife.kish(counts)),
                       df_kish=jackknife.df_kish(counts))
    if kv is None:
        out.lost("k", "dataset", "", ALL, **columns)
    else:
        out.add("dataset", "", ALL, k_hat=kv.k_hat, k_ct=kv.k_ct, k_star=kv.k_star, k_member=kv.k_member,
                **columns)


def _observed_rows(out: _Rows, net: pipeline.Observed, design_row: str, **extra) -> None:
    """One row per budget of a network: its statistics and the analytic expectations of the size formula."""
    for i, kappa in enumerate(net.kappas):
        st, f = net.stats[i], net.n3b[i]
        out.add("observed", f"{net.score}.{kap(kappa)}", design_row, score=net.score, kappa=float(kappa),
                K=net.Ks[i], n_edges=min(net.Ks[i], len(net.edges)), tri=st.tri, t2=st.t2, t3=st.t3, m=st.m,
                wedges=st.wedges, transitivity=st.transitivity, tau=net.tau[i], n_const=net.n_const,
                formula_n3=net.n3[i], formula_n3b=f.mu, formula_n3b_t2=f.t2, formula_n3b_t3=f.t3, **extra)


# ----------------------------------------------------------------------------
# Graph nulls
# ----------------------------------------------------------------------------


def _null_units(score: str, kappa, null: str) -> list[tuple[str, str, int]]:
    """``(unit, statistic, B)`` of the rows of one graph null: Tri, and M under N1 and N1b, at B and at 39."""
    sizes = [B_GRAPH] + ([pipeline.B_FIRST] if B_GRAPH > pipeline.B_FIRST else [])
    stats = ("tri", "m") if null in ("n1", "n1b") else ("tri",)
    return [(f"{score}.{kap(kappa)}.{null}.{stat}.b{B:03d}", stat, B) for stat in stats for B in sizes]


def _null_rows(out: _Rows, block: str, res, design_row: str, score: str, kappa, null: str) -> None:
    """The rows of one graph null of one network (``res``: a ``pipeline.NullResult``, None when ``block``
    failed): for Tri, and for M under N1 and N1b, one row at all B graphs and one at the first 39."""
    for unit, stat, B in _null_units(score, kappa, null):
        base = {"score": score, "kappa": float(kappa), "null": null, "statistic": stat, "B": B}
        if res is None:
            out.lost(block, "graph_null", unit, design_row, **base)
            continue
        whole = B == res.B
        values = (res.tri if stat == "tri" else res.m)[:B]
        obs = res.tri_obs if stat == "tri" else res.m_obs
        p = {("tri", True): res.p_tri, ("tri", False): res.p_tri_first, ("m", True): res.p_m,
             ("m", False): res.p_m_first}[(stat, whole)]
        mean, sd = _moments(values)
        directed = null in ("n1", "n1b")
        columns = {"K": res.K, "obs": obs, "null_mean": mean, "null_sd": sd, "ratio": _ratio(obs, mean),
                   "c2": _ratio(sd * sd, mean * mean) if sd == sd else math.nan, "factor": res.factor,
                   "mixed": res.mixed, "mix_steps": len(res.steps),
                   "repeated": res.factor > swaps.ATTEMPTS[null], "accept_rate": float(np.mean(res.accept[:B])),
                   "formula": res.formula if stat == "tri" else math.nan,
                   "ffl_mean": float(np.mean(res.ffl[:B])) if directed else math.nan,
                   "self_loops_mean": float(np.mean(res.self_loops[:B])) if directed else math.nan}
        for i, step in enumerate(res.steps[:2], start=1):
            columns.update({f"mix{i}_diff": abs(step.mean_a - step.mean_b), f"mix{i}_threshold": step.threshold,
                            f"mix{i}_failed": step.failed})
        out.add("graph_null", unit, design_row, **base, **columns, **_test(p))


# ----------------------------------------------------------------------------
# N4, N4+R, N5
# ----------------------------------------------------------------------------


def _n4_rows(out: _Rows, block: str, res, score: str, role: str, design_row: str, k, kappas: Sequence,
             **extra) -> None:
    """The rows of a data-level null at one k (``res``: a ``pipeline.N4Result``, None when ``block`` failed):
    per budget, theta with the test of Tri, theta^cal with the test of Tri / E_N3b[Tri | G] and theta^M with the
    test of M."""
    for kappa in kappas:
        for stat in N4_STATISTICS:
            unit = f"{score}.{role}.{kap(kappa)}.{stat}"
            base = {"score": score, "role": role, "k": math.nan if k is None else k, "kappa": float(kappa),
                    "statistic": stat, **extra}
            if res is None:
                out.lost(block, "n4", unit, design_row, **base)
                continue
            i = res.index(kappa)
            with np.errstate(divide="ignore", invalid="ignore"):
                if stat == "theta":
                    obs, values, p, estimate = res.tri_obs[i], res.tri[:, i], res.p_tri[i], res.theta[i]
                elif stat == "theta_m":
                    obs, values, p, estimate = res.m_obs[i], res.m[:, i], res.p_m[i], res.theta_m[i]
                else:
                    obs = np.float64(res.tri_obs[i]) / res.obs_mean_first[i]
                    values, p, estimate = res.tri[:, i] / res.null_mean[:, i], res.p_cal[i], res.theta_cal[i]
            mean, sd = _moments(values)
            columns = {"estimate": estimate, "K": res.Ks[i], "B": res.B, "ranks": res.ranks, "factor": res.factor,
                       "obs": obs, "rep_mean": mean, "rep_sd": sd, "rep_zero": int(np.count_nonzero(values == 0)),
                       "rep_n_const_mean": float(np.mean(res.n_const)), "rep_n_const_max": int(np.max(res.n_const))}
            if stat == "theta_cal":
                columns.update(null_mean=res.obs_mean[i], null_mean_first=res.obs_mean_first[i], c2=res.obs_c2[i],
                               B_graph=res.obs_B[i], rep_null_mean=float(np.mean(res.null_mean[:, i])))
            out.add("n4", unit, design_row, **base, **columns, **_fit(res.model.info), **_test(p))


def _n4r_rows(out: _Rows, block: str, res, unit: str, k) -> None:
    """The row of N4+R or of N4+R_noTT (``res``: a ``pipeline.N4RResult``, None when ``block`` failed): theta^+R
    with the test of Tri, the calibration record and the genes at the variance floor."""
    base = {"k": math.nan if k is None else k, "kappa": float(KAPPA), "statistic": "theta_plus_r"}
    if res is None:
        out.lost(block, "n4r", unit, unit, **base)
        return
    mean, sd = _moments(res.tri)
    kept = [i for i, (c, _) in enumerate(res.evaluations) if c == res.c]
    taus = res.pilot_taus[kept[0]] if kept and kept[0] < len(res.pilot_taus) else ()
    columns = {"estimate": res.theta_plus_r, "K": res.K, "B": res.B, "ranks": res.ranks, "obs": res.tri_obs,
               "rep_mean": mean, "rep_sd": sd, "rep_zero": int(np.count_nonzero(res.tri == 0)),
               "rep_n_const_mean": float(np.mean(res.n_const)), "c": res.c, "target": res.target,
               "n_evaluations": len(res.evaluations),
               "pilot_tau": float(np.median(taus)) if len(taus) else math.nan,
               "pilot_tau_min": float(np.min(taus)) if len(taus) else math.nan,
               "pilot_tau_max": float(np.max(taus)) if len(taus) else math.nan, "mean_floor": res.mean_floor,
               "accept_rate": float(np.mean(res.accept)), "m_obs": res.m_obs, "m_rep_mean": float(np.mean(res.m)),
               "p_m": res.p_m.two}
    for i, (c, tau) in enumerate(res.evaluations, start=1):
        columns.update({f"eval{i}_c": c, f"eval{i}_tau": tau})
    out.add("n4r", unit, unit, **base, **columns, **_test(res.p_tri))


def _n5(cell, params, parts, inputs, streams: Streams, keys: np.ndarray, B: int) -> dict:
    """Tri, M and the FFL count of G* of ``B`` N5 replicates of a dataset: the generator of the cell with G*
    rewired, on the labels ``streams.n5(b)``, each analysed by the observed-network step at kappa = 10 with the
    tie keys of the dataset."""
    tri, m, ffl = (np.zeros(B, dtype=np.int64) for _ in range(3))
    for b in range(B):
        drawn = generator.n5_dataset(cell, params, parts, streams.n5(b), inputs, counts=False)
        st = pipeline.observe(drawn.X, cell.n_tf, keys, (KAPPA,), keep_ranks=False).stat(KAPPA)
        tri[b], m[b], ffl[b] = st.tri, st.m, drawn.info["F"]
    return {"tri": tri, "m": m, "ffl": ffl}


def _n5_row(out: _Rows, found: dict, unit: str, design_row: str, obs: pipeline.Observed, test: bool) -> None:
    tri, st = found["tri"], obs.stat(KAPPA)
    mean, sd = _moments(tri)
    columns = {"estimate": float(n4.theta(st.tri, tri)), "kappa": float(KAPPA), "K": obs.K(KAPPA), "B": tri.size,
               "statistic": "tri", "obs": st.tri, "n5_n": tri.size, "n5_mean": mean, "n5_sd": sd,
               "n5_zero": int(np.count_nonzero(tri == 0)), "n5_m_mean": float(np.mean(found["m"])),
               "n5_ffl_mean": float(np.mean(found["ffl"]))}
    out.add("n5", unit, design_row, **columns, **(_test(_mc(st.tri, tri)) if test else {}))


# ----------------------------------------------------------------------------
# Labels of the jackknife
# ----------------------------------------------------------------------------


def _label_rows(out: _Rows, block: str, jk, res, member: str, score: str, design_row: str, k, kappas: Sequence,
                **extra) -> None:
    """One row per statistic and budget of the jackknife of one k (``jk``: a ``pipeline.JackknifeResult`` and
    ``res`` the full-data ``N4Result`` of that k; None when ``block`` failed): the interval at df =
    floor(D_Kish) - 1 with its label, the limits and the label at D - 1, the variance components, v and the
    flags.  ``decision`` is 1 for a decisive label ('excess' or 'deficit'), 0 for the two others.  The two flags
    are missing unless the interval and V_J, V_MC and V_MC^g are finite: without them the comparisons have no
    value, and a table must not read such a row as 'not flagged'."""
    for kappa in kappas:
        for stat in pipeline.STATISTICS:
            unit = f"{member}.{score}.{kap(kappa)}.{stat}"
            base = {"member": member, "score": score, "k": math.nan if k is None else k, "kappa": float(kappa),
                    "statistic": stat, **extra}
            if jk is None:
                out.lost(block, "label", unit, design_row, **base)
                continue
            entry = jk.entries[(k, stat, kappa)]
            iv, fold = entry.interval, entry.theta_fold
            finite = np.isfinite(fold)
            flags = iv.finite and all(math.isfinite(x) for x in (iv.V_J, iv.V_MC, iv.V_MC_g))
            columns = {
                "estimate": iv.estimate, "se": iv.se, "df": iv.df, "lower": iv.lower, "upper": iv.upper,
                "label": entry.label, "decision": int(labels.is_decisive(entry.label)) if iv.finite else None,
                "df_d1": jk.D - 1, "lower_d1": iv.lower_d1, "upper_d1": iv.upper_d1, "label_d1": entry.label_d1,
                "V": iv.V, "V_J": iv.V_J, "V_MC": iv.V_MC, "V_MC_g": iv.V_MC_g, "v": entry.v,
                "flag_mc": entry.flag_mc if flags else None, "flag_budget": entry.flag_budget if flags else None,
                "mc_full": iv.mc_full,
                "mc_g_full": iv.mc_g_full, "D": jk.D, "d_kish": jk.d_kish, "B_fold": jk.B_fold, "B": res.B,
                "ranks": jk.ranks, "factor": jk.factor,
                "fold_min": float(fold[finite].min()) if finite.any() else math.nan,
                "fold_max": float(fold[finite].max()) if finite.any() else math.nan,
                "fold_mean": float(fold[finite].mean()) if finite.any() else math.nan, **_folds(jk.fits[k])}
            out.add("label", unit, design_row, DECIDED if iv.finite else NOT_FINITE, **base, **columns)


# ----------------------------------------------------------------------------
# Closure test, d-separation truth and provenance
# ----------------------------------------------------------------------------


def _provenance(params, triangles: np.ndarray) -> tuple:
    """``dsep.provenance`` of the triangles in the true model, with the reverse arcs of non-zero weight only."""
    rev = np.asarray(params.mutual).reshape(-1, 2)[np.asarray(params.mutual_weights) != 0]
    return dsep.provenance(params.arcs, rev, params.loadings, triangles)


def _provenance_rows(out: _Rows, prov: tuple) -> None:
    """Triangles of the kappa = 10 network per provenance class and program sharing, with the two flags."""
    code, shares, common_parent, outside = prov
    cls = 2 * code.astype(np.int64) + shares
    n, n_common, n_outside = (np.bincount(cls[mask], minlength=2 * len(dsep.CLASSES))
                              for mask in (slice(None), common_parent, outside))
    for c, name in enumerate(dsep.CLASSES):
        for s in (0, 1):
            j = 2 * c + s
            out.add("provenance", f"{name}.{'prog' if s else 'noprog'}", ALL, prov_class=name, shares_program=s,
                    n_tri=n[j], n_common_parent=n_common[j], n_outside_path=n_outside[j])


def _closure(X: np.ndarray, donor, model, obs: pipeline.Observed, tests, streams: Streams, jk):
    """The closure test of the kappa = 10 network on the fit ``model``: ``(ClosureResult, fold fit record)``.

    The folds are the donors where the dataset has donors (the fold fits of the jackknife ``jk`` at the k of the
    model, or the same fits made here; df = floor(D_Kish) - 1) and ``GROUPS`` seeded pseudo-donor groups of equal
    size otherwise (df = their number less one)."""
    if jk is not None:
        z, df, fits = jk.z_folds[model.k], jk.df, jk.fits[model.k]
    else:
        if donor is not None:
            groups, df = donor, jackknife.df_kish(np.bincount(donor))
        else:
            groups = closure.pseudo_donor_groups(streams.closure_groups(), X.shape[0], GROUPS)
            df = np.unique(groups).size - 1
        folds = pipeline.fold_closure(X, groups, model, tests)
        z, fits = folds.z, folds.fits
    return pipeline.closure_block(model, obs, KAPPA, z, df), fits


def _closure_lost(out: _Rows, block: str, k) -> None:
    for group in CLOSURE_SHARES:
        out.lost(block, "closure_share", group, "closure", k=math.nan if k is None else k)


def _closure_rows(out: _Rows, clo, fits, model, truths: np.ndarray, prov: tuple, n_tf: int) -> None:
    """The counts of the closure test of one dataset by class, and its shares.

    Per test (``closure_test``): tests, decided tests, rejections at 0.05 and failures by conditioning set, by
    whether the pair is d-separated given that set and by whether the triangle is a true FFL; per triangle
    (``closure_triangle``): triangles, FFL-compatible calls and triangles without a call by whether the
    intersection-union null holds, provenance class and program sharing; the same for the Fisher-z reference;
    ``closure_share``: the FFL-compatible share and the true-FFL share over all, two-TF and three-TF triangles.
    """
    tests, res, ref = clo.tests, clo.result, clo.fisher
    code, shares, common_parent, outside = prov
    n_tri = len(clo.triangles)
    true_ffl = code == dsep.FFL
    cls = 4 * np.asarray(tests.given_w, dtype=np.int64) + 2 * truths.astype(np.int64) + true_ffl[tests.tri]
    decided, ref_decided = np.isfinite(res.p), np.isfinite(ref.p)
    with np.errstate(invalid="ignore"):
        masks = (slice(None), decided, res.p <= closure.ALPHA, ref_decided, ref.p <= closure.ALPHA)
    n, n_dec, n_rej, f_dec, f_rej = (np.bincount(cls[mask], minlength=8) for mask in masks)
    for j in range(8):
        given, dsep_, ffl = j // 4, j // 2 % 2, j % 2
        unit = f"{GIVEN[given]}.{'dsep' if dsep_ else 'dcon'}.{'ffl' if ffl else 'other'}"
        out.add("closure_test", unit, "closure", given=GIVEN[given], dsep=dsep_, true_ffl=ffl, n_tests=n[j],
                n_decided=n_dec[j], n_reject=n_rej[j], n_failed=n[j] - n_dec[j], n_decided_fisher=f_dec[j],
                n_reject_fisher=f_rej[j], df=clo.df)

    iu = dsep.triangle_null(tests, truths, n_tri)
    n_classes = len(dsep.CLASSES)
    cls = 2 * n_classes * iu.astype(np.int64) + 2 * code.astype(np.int64) + shares
    masks = (slice(None), clo.ffl, clo.failed, clo.fisher_ffl, clo.fisher_failed, common_parent, outside)
    n, n_ffl, n_failed, f_ffl, f_failed, n_common, n_outside = (
        np.bincount(cls[mask], minlength=4 * n_classes) for mask in masks)
    for null in (1, 0):
        for c, name in enumerate(dsep.CLASSES):
            for s in (0, 1):
                j = 2 * n_classes * null + 2 * c + s
                unit = f"{'null' if null else 'alt'}.{name}.{'prog' if s else 'noprog'}"
                out.add("closure_triangle", unit, "closure", iu_null=null, prov_class=name, shares_program=s,
                        n_tri=n[j], n_called=n_ffl[j], n_failed=n_failed[j], n_called_fisher=f_ffl[j],
                        n_failed_fisher=f_failed[j], n_common_parent=n_common[j], n_outside_path=n_outside[j],
                        df=clo.df)

    three = clo.triangles[:, 2] < n_tf
    errors = [e for e in fits["error"] if e is not None]
    for g, (group, mask) in enumerate(zip(CLOSURE_SHARES, (np.ones(n_tri, dtype=bool), ~three, three))):
        total, called, failed = (int(x[g]) for x in (clo.shares.n_tri, clo.shares.n_ffl, clo.shares.n_failed))
        n_true = int(np.count_nonzero(true_ffl & mask))
        status = UNTESTABLE if total == 0 else NOT_FINITE if failed == total else DECIDED
        columns = {"estimate": clo.shares.share[g], "df": clo.df, "k": clo.k, "n_tri": total, "n_called": called,
                   "n_failed": failed, "share_fisher": clo.fisher_shares.share[g],
                   "n_called_fisher": clo.fisher_shares.n_ffl[g], "n_failed_fisher": clo.fisher_shares.n_failed[g],
                   "n_true_ffl": n_true, "true_share": _ratio(n_true, total), "D": clo.D,
                   "n_tests": len(tests.tri), "n_failed_tests": clo.n_failed_tests}
        if errors:
            columns["note"] = errors[0]
        out.add("closure_share", group, "closure", status, **columns, **_fit(model.info), **_folds(fits))


# ----------------------------------------------------------------------------
# The PIT pilot of a cell
# ----------------------------------------------------------------------------


def has_pilot(cell) -> bool:
    """Whether the cell has N4 replicates and so a PIT pilot (every arm but CLO)."""
    return bool(design.inner_kappas(cell))


def pilot(cell, inputs) -> dict:
    """The PIT acceptance pilot of ``motifs.n4`` (6) on the timing-only dataset ``timing0`` of a cell.

    The dataset is generated from its own labels (in arm A with the parameter parts of the cell), k_hat, k_ct and
    k* are computed on it, N4 is fitted at k* and, where the cell has the k member, at min(2k*, 50), and
    ``n4.pit_pilot`` compares PIT and exact ranks on ``PILOT_J`` latent draws at the budgets with inner graphs
    (kappa 10; in arm A 10 and 2.5).  Returns a plain dict for a JSON file: ``cell``, ``dataset``, ``n``, ``p``,
    ``kappas``, ``Ks``, ``J``, ``k_hat``, ``k_ct``, ``k_star``, ``k_member`` (None where the pilot does not run
    there), ``ks`` (the k with a fit), ``use_pit``, ``ranks`` ('pit' if ``use_pit``, else 'exact': the argument
    of :func:`analyse` for every replicate of the cell), ``rows`` (one dict per k and budget, as
    ``n4.pit_pilot`` writes them, with ``kappa``), ``note`` (the error of a fit that failed, which sets exact
    ranks) and ``seconds``.  No observed network, test decision, estimate or label of the dataset is computed.
    """
    if not has_pilot(cell):
        raise ValueError(f"{cell.label} has no N4 replicates and so no PIT pilot")
    start = time.perf_counter()
    label = design.dataset_label(cell, "timing", design.TIMING)
    parts = design.parts(cell, "timing", design.TIMING)
    data = generator.dataset(cell, _parameters(cell, parts, inputs), parts, inputs, counts=False)
    streams = Streams(label)
    keys = graph.tie_keys(streams.tie_key(), cell.n_tf, cell.p)
    kappas = design.inner_kappas(cell)
    Ks = [graph.budget(kappa, cell.n_tf) for kappa in kappas]
    out = {"cell": cell.label, "dataset": label, "n": int(data.X.shape[0]), "p": int(cell.p),
           "kappas": [float(kappa) for kappa in kappas], "Ks": Ks, "J": int(PILOT_J), "k_hat": None, "k_ct": None,
           "k_star": None, "k_member": None, "ks": [], "use_pit": False, "ranks": "exact", "rows": [], "note": ""}
    try:
        lat = pipeline.latent(data.X)
        kv = pipeline.k_values(lat, data.type_counts)
        ks = sorted({kv.k_star, kv.k_member} if design.pilot_k_member(cell) else {kv.k_star})
        out.update(k_hat=kv.k_hat, k_ct=kv.k_ct, k_star=kv.k_star, ks=ks,
                   k_member=kv.k_member if design.pilot_k_member(cell) else None)
        found = n4.pit_pilot({k: n4.fit(None, k, lat=lat) for k in ks}, streams, cell.n_tf, keys, Ks, PILOT_J)
    except pipeline.FIT_FAILURES as err:
        out["note"] = f"{type(err).__name__}: {err}"
    else:
        kappa_of = dict(zip(Ks, out["kappas"]))
        out["rows"] = [{"kappa": kappa_of[row["K"]],
                        **{name: v.item() if isinstance(v, np.generic) else v for name, v in row.items()}}
                       for row in found.rows]
        out["use_pit"] = bool(found.use_pit)
        out["ranks"] = "pit" if found.use_pit else "exact"
    out["seconds"] = time.perf_counter() - start
    return out


# ----------------------------------------------------------------------------
# One replicate
# ----------------------------------------------------------------------------


def analyse(cell, r: int, inputs, ranks: str) -> list[dict]:
    """The record rows of replicate ``r`` of ``cell`` (module docstring: method list and record layout).

    ``inputs``: the real-design inputs of the generator (``sim/motifs/inputs.py``).  ``ranks``: 'pit' or 'exact',
    the outcome of the cell's pilot (:func:`pilot`).  The rows depend on the labels of the replicate only: the
    same call gives the same rows in any process and after any other replicate, except the seconds of the
    ``timing`` rows.
    """
    if ranks not in n4.RANKS:
        raise ValueError(f"ranks is one of {n4.RANKS}, not {ranks!r}")
    total = time.perf_counter()
    r = int(r)
    out = _Rows(r)
    label = design.dataset_label(cell, "rep", r)
    parts = design.parts(cell, "rep", r)
    streams = Streams(label)
    n_tf, p = cell.n_tf, cell.p

    def on(method: str) -> bool:
        return r in design.reps(cell, method)

    # the dataset, its networks, k
    with out.timed("generate"):
        params = _parameters(cell, parts, inputs)
        data = generator.dataset(cell, params, parts, inputs, counts=False)
    X, donor = data.X, data.donor
    with out.timed("observe"):
        keys = graph.tie_keys(streams.tie_key(), n_tf, p)
        obs = pipeline.observe(X, n_tf, keys, cell.kappas)
        triangles, tests = pipeline.closure_tests(obs, KAPPA)
    found = out.run("k", lambda: _k_values(X, obs, data.type_counts))
    lat, kv = found if found is not None else (None, None)
    k_star = None if kv is None else kv.k_star
    _dataset_row(out, cell, params, data, obs, kv, ranks)
    _observed_rows(out, obs, ALL)
    with out.timed("truth"):
        prov = _provenance(params, triangles)
    _provenance_rows(out, prov)

    # graph nulls: the four nulls at kappa = 10 with the mixing rule, N3b at the other budgets at its length
    inner = design.inner_kappas(cell)
    plan = _roles(cell, r, kv)
    others = [kappa for kappa in cell.kappas if kappa != KAPPA]
    nulls, obs_null, factor = None, {}, float(swaps.ATTEMPTS["n3b"])
    if on("nulls"):
        nulls = out.run("nulls", lambda: pipeline.graph_tests(obs, streams, KAPPA, swaps.NULLS, B_GRAPH))
        for null in swaps.NULLS:
            _null_rows(out, "nulls", None if nulls is None else nulls[null], "nulls", "s1", KAPPA, null)
        if nulls is not None:
            obs_null[KAPPA], factor = nulls["n3b"], nulls["n3b"].factor
    elif plan and inner:
        raise ValueError(f"{label}: N4 with inner graphs needs the N3b graphs of the observed network")
    n3b_block = {}                      # one block per budget, so that a failure at one budget stays there
    for kappa in others:
        if on("n3b_kappa") or (plan and kappa in inner):
            n3b_block[kappa] = f"n3b_kappa.{kap(kappa)}"
            res = out.run(n3b_block[kappa], lambda: pipeline.graph_tests(
                obs, streams, kappa, ("n3b",), B_GRAPH, mix=False, factor=factor)["n3b"],
                needs=("nulls",), timer="n3b_kappa")
            if res is not None:
                obs_null[kappa] = res
            if on("n3b_kappa"):
                _null_rows(out, n3b_block[kappa], res, "n3b_kappa", "s1", kappa, "n3b")

    # N4 at every k of the replicate (one fit and one set of replicates per k, whatever its roles); a run rests
    # on the k values and on the observed N3b graphs of its inner budgets, not on N3b at another budget
    n4_needs = ("k", "nulls", *(n3b_block[kappa] for kappa in inner if kappa in n3b_block))
    fold_ks = _fold_ks(kv, on) if on("jackknife") else ()
    keep = set(fold_ks) | ({k_star} if on("s2") else set())
    n4_res: dict = {}
    n4_block: dict = {}
    for role, design_row, k in plan:
        if k is None:
            n4_block[k] = "k"
        elif k not in n4_block:
            n4_block[k] = f"n4.k{k:02d}"
            n4_res[k] = out.run(n4_block[k], lambda: pipeline.n4_block(
                X, obs, k, streams, B_N4, inner, ranks, factor, lat, obs_null, B_FOLD if k in keep else 0),
                needs=n4_needs)
        extra = {"k_equal": int(k == k_star)} if role == "kmember" and k is not None else {}
        _n4_rows(out, n4_block[k], n4_res.get(k), "s1", role, design_row, k, inner, **extra)

    # arm A: the donor jackknife at k* and at the member k from one pass over the folds
    jk = None
    if on("jackknife"):
        results = {k: n4_res[k] for k in fold_ks if n4_res.get(k) is not None}
        jk = out.run("jackknife", lambda: pipeline.jackknife_block(
            X, donor, obs, results, streams, B_fold=B_FOLD, B_graph=B_GRAPH, tests=tests),
            needs=(n4_block.get(k_star, "k"),))
        _label_rows(out, "jackknife", jk, n4_res.get(k_star), "primary", "s1", "jackknife", k_star, inner)
        if on("k_member"):
            k = None if kv is None else kv.k_member
            lost = "jackknife" if jk is None or k in results else n4_block.get(k, "k")
            _label_rows(out, lost, jk if k in results else None, n4_res.get(k), "kmember", "s1", "k_member", k,
                        inner, k_equal=int(k == k_star and k is not None))
        for k in fold_ks:
            if k != k_star and n4_res.get(k) is not None:
                n4_res[k].draws.clear()

    # arm A: S2 with N4^W at k*, on the draws of the S1 replicates
    if on("s2"):
        res = n4_res.get(k_star)
        s2 = out.run("s2", lambda: pipeline.s2_block(
            X, donor, data.block, n_tf, keys, k_star, streams, B=B_N4, B_fold=B_FOLD, B_graph=B_GRAPH,
            draws=None if res is None else res.draws), needs=("k",))
        if s2 is None:
            out.lost("s2", "observed", f"s2.{kap(KAPPA)}", "s2", score="s2", kappa=float(KAPPA))
        else:
            _observed_rows(out, s2.net, "s2", W_min=s2.W_min, n_below=s2.n_below, n_blocks=s2.n_blocks,
                           n_ineligible=s2.n_ineligible)
        _null_rows(out, "s2", None if s2 is None else s2.null, "s2", "s2", KAPPA, "n3b")
        _n4_rows(out, "s2", None if s2 is None else s2.n4, "s2", "kstar", "s2", k_star, (KAPPA,))
        _label_rows(out, "s2", None if s2 is None else s2.jackknife, None if s2 is None else s2.n4, "primary",
                    "s2", "s2", k_star, (KAPPA,))
        del s2
    if n4_res.get(k_star) is not None:
        n4_res[k_star].draws.clear()

    # the fit at k* for the blocks that rest on it
    model, model_block = None, "k"
    if any(on(name) for name in ("closure", "n4r", "n4r_nott", "variants")) and k_star is not None:
        if k_star in n4_block:
            model_block = n4_block[k_star]
            model = None if n4_res.get(k_star) is None else n4_res[k_star].model
        else:
            model_block = "fit"
            model = out.run("fit", lambda: n4.fit(None, k_star, lat=lat))

    if on("closure"):
        needs = (model_block, "jackknife") if jk is not None or "jackknife" in out.failed else (model_block,)
        found = out.run("closure", lambda: _closure(X, donor, model, obs, tests, streams, jk), needs=needs)
        if found is None:
            _closure_lost(out, "closure", k_star)
        else:
            with out.timed("truth"):
                truths = dsep.test_truths(dsep.Model(params.arcs, p), p, tests)
            _closure_rows(out, found[0], found[1], model, truths, prov, n_tf)

    r4 = None
    if on("n4r"):
        r4 = out.run("n4r", lambda: pipeline.n4r_block(model, obs, streams, B=B_N4, ranks=ranks),
                     needs=(model_block,))
        _n4r_rows(out, "n4r", r4, "n4r", k_star)
    if on("n4r_nott"):
        rn = out.run("n4r_nott", lambda: pipeline.n4r_block(
            model, obs, streams, B=B_N4, ranks=ranks, nott=True, plan=None if r4 is None else r4.plan),
            needs=("n4r",) if on("n4r") else (model_block,))
        _n4r_rows(out, "n4r_nott", rn, "n4r_nott", k_star)

    for name, unit, B in (("n5", "test", B_N4), ("n5_oracle", "oracle", B_ORACLE)):
        if on(name):
            with out.timed(name):
                found = _n5(cell, params, parts, inputs, streams, keys, B)
            _n5_row(out, found, unit, name, obs, test=name == "n5")

    if on("variants"):
        found = out.run("variants", lambda: pipeline.variant_tests(X, obs, model, streams, B=B_GRAPH, kappa=KAPPA),
                        needs=(model_block,))
        for token in ("fadj", "lw"):
            if found is None:
                out.lost("variants", "observed", f"{token}.{kap(KAPPA)}", "variants", score=token,
                         kappa=float(KAPPA))
            else:
                _observed_rows(out, found[token].net, "variants")
            _null_rows(out, "variants", None if found is None else found[token].null, "variants", token, KAPPA,
                       "n3b")

    out.seconds["total"] = time.perf_counter() - total
    for block, seconds in out.seconds.items():
        out.add("timing", block, ALL, seconds=float(seconds))
    return out.rows


def _k_values(X: np.ndarray, obs: pipeline.Observed, type_counts):
    """The latent correlation of the dataset (from the midranks of the observed network) and its k values."""
    lat = pipeline.latent(X, obs.ranks)
    return lat, pipeline.k_values(lat, type_counts)


def _roles(cell, r: int, kv) -> list[tuple[str, str, int | None]]:
    """``(role, design row, k)`` of the N4 runs of replicate ``r``, in the order of ``ROLES``; k is None where
    it rests on k values that could not be computed."""
    def on(method: str) -> bool:
        return r in design.reps(cell, method)

    low, high = design.k_misspecified(cell)
    star = None if kv is None else kv.k_star
    member = None if kv is None else kv.k_member
    planned = (("kstar", "n4", star, on("n4")), ("k0", "n4_k0", cell.k0, on("n4_k0")),
               ("kmis_low", "n4_kmis", low, on("n4_kmis")), ("kmis_high", "n4_kmis", high, on("n4_kmis")),
               ("kmember", "k_member", member, on("k_member")))
    return [(role, row, None if kv is None else int(k)) for role, row, k, wanted in planned if wanted]


def _fold_ks(kv, on: Callable[[str], bool]) -> tuple:
    """The k of the jackknife pass: k* and, on a replicate with the k member, min(2k*, 50) when it differs."""
    if kv is None:
        return ()
    if on("k_member") and kv.k_member != kv.k_star:
        return (kv.k_star, kv.k_member)
    return (kv.k_star,)
