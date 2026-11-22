"""Analysis of one replicate dataset of a C1 design cell by every method that the design plans for it.

:func:`analyse` takes a design cell, a replicate index and the dataset of that replicate and returns the record
rows of ``sagmb.sim.store``: one row per method and test unit of every row of ``cell.rows_at(r)``.  The dataset is
analysed with the application code (``sim.cond_generator``): the within-unit statistics and the grouped jackknife of
``sagmb.cond.unit``, the stage-2 fit of ``sagmb.cond.stage2``, the naive tests of ``sagmb.cond.naive`` and the
comparators of ``sagmb.cond.comparators``.  This module covers the cell-level scenarios S0, S1, S2, S2b, S3, the
compositional, run and misspecification arms and the D-var unit study; S4a, S4b, S5 and S6 have their own modules
and enter through :data:`ANALYSERS`.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``):

* ``sim.cond_generator``: 'analysed with the application code'; the randomness of a method comes from the
  sub-stream ``<data stream>.<token>`` (``jk``, ``cwb``, ``m1``, ``m3``, ``memento``).
* ``cond.eligibility``, ``cond.unit_variance``, ``cond.unit_statistic``, ``cond.donor_state_value``: a unit enters a
  scale when its block holds at least ``shared.block_min_cells`` cells, passes ``shared.block_gene_detection`` for
  both genes and its statistic and jackknife exist (on L and L2: V-hat > 0 and R-hat >= 0.1 for both genes).
* ``cond.stage2``: the fit, the contrast t at m = 0 with its 95% interval, TREAT at m = 0.1 and the HTZ omnibus; a
  contrast with fewer than 4 degrees of freedom is not testable.
* ``sim.cond_j_min_size``: in the rule cells with J = 4 the floor of 4 degrees of freedom is not applied to the
  scale-O contrast t of state 1; a testable replicate with a failed fit or without a statistic is a failure, which
  the rule counts as a rejection.
* ``cond.l_scale_switch``: on scale L a state is eligible when at least 5 of its donors have an L-eligible unit;
  the contrast is state 1 against the unweighted mean of the other L-eligible states and is testable when state 1
  and another state are L-eligible and its degrees of freedom reach 4.
* ``sim.cond_methods``, ``cond.naive_methods``, ``cond.methods_roles``, ``cond.memento``: M0 and M0b on the pooled
  cells of the states; PB1; HKSJ, M3, M1 and memento on state 1 against state 2; the CWB comparator on the scale-O
  fit.
* ``sim.cond_s0`` to ``sim.cond_s3``, ``sim.cond_misspec``, ``sim.cond_compositional`` (each replicate analysed with
  lib_nondom and with lib_all), ``sim.cond_run`` (the run-split placebo of every unit), ``sim.cond_dvar`` (the
  variance estimates of one block, no stage 2), ``sim.cond_s2`` (the contrasts of states 1 and 2 and the E5a
  components of the comparator pools of M0), ``cond.size_formula`` (the realised design of M0b).
* ``sim.run_rules`` (ii): one row per replicate, method and test unit with the decision, p-value, estimate, SE, df
  and the status 'decided', 'untestable' or the failure reason.  A method that cannot be computed gives a row and
  never an exception.

Record layout.  Every row holds ``replicate``, ``method`` (the method of the design row, or ``dataset``), ``unit``,
``scale``, ``analysis`` and ``status``, then what its kind needs:

* ``dataset``, unit '': ``n_units``, ``n_cells``, ``redraws``, ``absent`` (the unit redraws of the generator).
* an M2 row, unit ``units`` (one per scale and analysis): ``n_units``, ``n_eligible`` (units that enter the scale),
  ``donors_<k>`` (donors of state k with such a unit), ``n_states`` and ``n_rows`` of the fit, ``tau2`` and
  ``mu_<k>``, the estimated mean of every state of the fit (the bias of mu-hat of ``sim.cond_metrics`` for any
  state); in S0, on every scale of the replicate, also the sums over the eligible units of z, z^2 and of the five
  variance estimates of D-var.
* an M2 row, unit ``state <k>``: the contrast of state k: ``decision`` (p < alpha), ``p_value``, ``estimate``,
  ``se``, ``df``, ``lo``, ``hi``, ``p_treat``, ``mu`` (the state mean) and ``testable`` (df >= 4).  The decision
  and the p-values are kept below the floor, with the status 'untestable', so that a table can report both counts.
* an M2 row, unit ``omnibus``: ``decision``, ``p_value``, ``df`` (the denominator df) and ``testable``.
* M0, M0b, PB1 (unit ``state <k>``), HKSJ, M3, M1, memento (unit ``state 1 vs state 2``) and CWB (unit
  ``omnibus``): the core columns; M0 in S2 with the E5a components of its comparator pool (``e5a_pooled``,
  ``e5a_w``, ``e5a_d``, ``e5a_s``); M0b with the four design terms of ``cond.size_formula`` (``sf_within``,
  ``sf_run``, ``sf_donor``, ``sf_shared``); memento with ``size_genes``.  PB1, HKSJ, M3, M1, memento and CWB also
  hold ``n_used`` (what the method ran on: the donors of the fit for PB1 and CWB, the donors with both states for
  HKSJ, M3 and memento, the pooled cells for M1), ``n_draws`` (the resampling draws used: B, the B_stop of a
  stopped test, the sign vectors of an exact test; 0 without resampling), ``n_exceed`` (the exceedances among
  them) and, where the method gives one, ``note`` (why a row is untestable, or the message of a failure, whose
  kind is the status).  PB1 has ``testable`` (df >= 4) when its contrast exists, and 0 when state 1 is not in the
  fit.
* the run-split placebo, one row per unit of the dataset (``donor <j> state <k>``): the test and ``n_run0``,
  ``n_run1``; a unit that fails the block rules is 'untestable'.
* D-var, unit ``block``, one row per scale: ``estimate`` (z), ``se`` and the five variance estimates
  (:data:`DVAR_COLUMNS`), ``n_cells``.

Order of the draws.  The units are taken in the order of their donor and then of their state.  The jackknife
allocations of the units are drawn in this order from one generator of the stream ``jk``; an analysis of the same
replicate with another library uses the same allocations.  M1 and memento receive the cells of states 1 and 2 in
the order of the units, and within a unit in the order of its block.
"""
from __future__ import annotations

import inspect
import math
from typing import Callable, NamedTuple

import numpy as np

from sagmb import common
from sagmb.cond import comparators as C
from sagmb.cond import naive as N
from sagmb.cond import stage2
from sagmb.cond import stats as S
from sagmb.cond import unit as U
from sagmb.sim.cond import design as D
from sagmb.sim.store import DECIDED, UNTESTABLE

ALPHA = float(common.PRESPECIFIED["shared"]["alpha"])
BLOCK_MIN = int(common.PRESPECIFIED["shared"]["block_min_cells"])
L_MIN_DONORS = 5                       # cond.l_scale_switch: donors with an L-eligible unit that make a state eligible
MIN_DONORS = {"O": 2, "D": 2, "L": L_MIN_DONORS, "L2": L_MIN_DONORS}     # rows that a state needs to enter a fit
TESTED_STATES = {"s2": (0, 1)}         # sim.cond_s2: the contrasts of states 1 and 2; elsewhere state 1
DATASET, UNITS, OMNIBUS, PAIR, BLOCK = "dataset", "units", "omnibus", "state 1 vs state 2", "block"
LIB_ALL = "lib_all"
NO_STATISTIC = "no statistic: a standard error of zero or no degrees of freedom"
NO_OMNIBUS = "no statistic: the covariance of the constraints is singular"
NO_POOLED = "no statistic: a gene without variance in the pooled cells of a state"
DVAR_COLUMNS = dict(zip(D.DVAR_ESTIMATES, ("v_inv_n3", "v_fieller", "v_bonett_wright", "v_jackknife",
                                           "v_jackknife_raw")))
E5A_COLUMNS = ("e5a_pooled", "e5a_w", "e5a_d", "e5a_s")
FORMULA_COLUMNS = ("sf_within", "sf_run", "sf_donor", "sf_shared")
MEMENTO_SIZE_GENES = inspect.signature(C.memento_test).parameters["size_genes"].default
SUM_COLUMNS = ("sum_z", "sum_z2") + tuple(f"sum_{c}" for c in DVAR_COLUMNS.values())


def state_unit(k: int) -> str:
    """The test unit of the contrast of the state with the 0-based code ``k``: 'state 1' for code 0."""
    return f"state {int(k) + 1}"


# ----------------------------------------------------------------------------
# Units
# ----------------------------------------------------------------------------


def block_passes(block: S.Block) -> bool:
    """The block rules of ``cond.eligibility`` that do not depend on the scale: at least
    ``shared.block_min_cells`` cells and ``shared.block_gene_detection`` for both genes of the pair."""
    return block.n_cells >= BLOCK_MIN and bool(S.detected(block, genes=(0, 1)).all())


def l2_deleted(raw_a, raw_b, lib_raw, groups) -> np.ndarray:
    """Scale L2 of one pair on the full block (entry 0) and on each sample without one jackknife group (entries
    1..G), NaN where it does not exist: array (G + 1,).

    The statistic of ``cond.scales``, log(1 + C-hat / (ybar_a ybar_b)) / sqrt(log(1 + V-hat_a / ybar_a^2)
    log(1 + V-hat_b / ybar_b^2)), from the sums of Y / lib, its squares and products and Y / lib^2 over the cells
    of each sample (the reference of the size factors cancels).  The full block needs R-hat >= 0.1 for both genes,
    a reduced sample V-hat > 0, as ``stats.block_r_scales`` applies them; a test compares the two to 1e-10.
    """
    ta = np.asarray(raw_a, dtype=float) / lib_raw
    tb = np.asarray(raw_b, dtype=float) / lib_raw
    cols = (ta, tb, ta * ta, tb * tb, ta * tb, ta / lib_raw, tb / lib_raw, np.ones(ta.shape))
    total = np.array([c.sum() for c in cols])[:, None]
    by_group = np.array([np.bincount(groups, weights=c, minlength=U.G) for c in cols])
    s1a, s1b, s2a, s2b, sab, qa, qb, m = np.concatenate([total, total - by_group], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        var_a = (s2a - s1a * s1a / m) / (m - 1.0)
        var_b = (s2b - s1b * s1b / m) / (m - 1.0)
        v_a, v_b = var_a - qa / m, var_b - qb / m
        ok = (v_a > S.V_HAT_TOL * var_a) & (v_b > S.V_HAT_TOL * var_b)
        ok[0] = ok[0] and v_a[0] >= S.R_HAT_MIN * var_a[0] and v_b[0] >= S.R_HAT_MIN * var_b[0]
        mean_a, mean_b = s1a / m, s1b / m
        arg = (sab - s1a * s1b / m) / (m - 1.0) / (mean_a * mean_b)
        ok &= 1.0 + arg > 0
        r = np.log1p(arg) / np.sqrt(np.log1p(v_a / mean_a ** 2) * np.log1p(v_b / mean_b ** 2))
    return np.where(ok, r, np.nan)


def l2_row(raw_a, raw_b, lib_raw, groups) -> np.ndarray:
    """Scale L2 of one pair as a row of ``unit.pair_z``: z, v, v before the floor, eligible, flagged, G'."""
    z = S.fisher_z(l2_deleted(raw_a, raw_b, lib_raw, groups), "L2")
    b = U.jackknife(z[:1], z[1:, None], len(lib_raw))
    return np.array([b.z[0], b.v[0], b.v_raw[0], float(b.eligible[0]), float(b.flagged[0]), float(b.n_defined[0])])


class Units:
    """The units of a dataset in the order of the analysis (donor, then state), with their jackknife allocations.

    ``donor``, ``state`` (0-based), ``n`` (cells) and ``ok`` (:func:`block_passes`) are arrays over the units;
    ``groups[i]`` is the allocation of unit i, drawn in this order from the stream ``jk`` of the replicate, None
    for a unit that fails the block rules.  The simulator gives one unit per donor and state.
    """

    def __init__(self, cell, r: int, dataset) -> None:
        self.units = sorted(dataset.units, key=lambda u: (u.donor, u.state))
        self.K = int(dataset.K)
        self.donor = np.array([u.donor for u in self.units], dtype=np.int64)
        self.state = np.array([u.state for u in self.units], dtype=np.int64)
        if self.state.size and (self.state.min() < 0 or self.state.max() >= self.K):
            raise ValueError(f"state codes must lie in 0..{self.K - 1}")
        if np.unique(self.donor * self.K + self.state).size != len(self.units):
            raise ValueError("a donor has two units in one state: the cell-level scenarios hold one unit per donor "
                             "and state")
        self.n = np.array([u.block.n_cells for u in self.units], dtype=np.int64)
        self.ok = np.array([block_passes(u.block) for u in self.units], dtype=bool)
        rng = common.rng(cell.stream(r, "jk"))
        self.groups = [U.jackknife_groups(int(n), rng) if ok else None for n, ok in zip(self.n, self.ok)]

    def __len__(self) -> int:
        return len(self.units)

    def lib(self, i: int, analysis: str = "") -> tuple[np.ndarray, np.ndarray]:
        """``(lib, lib_raw)`` of unit i: lib_nondom, or lib_all for both in the lib_all analysis."""
        u = self.units[i]
        if analysis == LIB_ALL:
            if u.lib_all is None:
                raise ValueError("the lib_all analysis needs lib_all of every unit")
            return u.lib_all, u.lib_all
        return u.block.lib, u.block.raw_lib

    def values(self, analysis: str = "", do_d: bool = True, do_l: bool = True, do_l2: bool = False) -> dict:
        """``{scale: array (n_units, 6)}``: the rows of ``unit.pair_z`` (z, v, v before the floor, eligible,
        flagged, G') of every unit on O, D and L, and on L2 when asked for.  A unit that fails the block rules,
        and a scale that is not asked for, is undefined (z NaN, not eligible)."""
        out = np.full((len(self), 3, 6), np.nan)
        out[:, :, U.ELIGIBLE:U.FLAGGED + 1] = 0.0
        l2 = out[:, 0].copy()
        for i in np.flatnonzero(self.ok):
            b, (lib, lib_raw) = self.units[i].block, self.lib(i, analysis)
            raw = b.raw_counts
            out[i] = U.pair_z(b.counts[0], b.counts[1], lib, self.groups[i], raw[0], raw[1], lib_raw, do_d, do_l)
            if do_l2:
                l2[i] = l2_row(raw[0], raw[1], lib_raw, self.groups[i])
        res = {s: out[:, k] for k, s in enumerate(U.KERNEL_SCALES)}
        if do_l2:
            res["L2"] = l2
        return res

    def cells(self, analysis: str = "", states=None) -> dict:
        """The cells of the units that pass the block rules (of ``states``, when given), units in order:
        ``ya``, ``yb``, ``lib`` and per cell ``state``, ``donor``, ``unit`` (the index of the unit) and ``run``
        (None unless every unit has runs)."""
        keep = [i for i in np.flatnonzero(self.ok) if states is None or self.state[i] in states]
        if not keep:
            empty = np.zeros(0)
            return {"ya": empty, "yb": empty, "lib": empty, "state": empty.astype(np.int64),
                    "donor": empty.astype(np.int64), "unit": empty.astype(np.int64), "run": None}
        n = self.n[keep]
        runs = [self.units[i].run for i in keep]
        return {"ya": np.concatenate([self.units[i].block.counts[0] for i in keep]).astype(float, copy=False),
                "yb": np.concatenate([self.units[i].block.counts[1] for i in keep]).astype(float, copy=False),
                "lib": np.concatenate([self.lib(i, analysis)[0] for i in keep]).astype(float, copy=False),
                "state": np.repeat(self.state[keep], n), "donor": np.repeat(self.donor[keep], n),
                "unit": np.repeat(np.asarray(keep, dtype=np.int64), n),
                "run": None if any(x is None for x in runs) else np.concatenate(runs).astype(np.int64)}


# ----------------------------------------------------------------------------
# Stage 2 of one scale
# ----------------------------------------------------------------------------


class Scale(NamedTuple):
    """The stage-2 input and fit of one scale: the donor-state values ``zeta`` and ``v`` of every unit (NaN for a
    unit that does not enter the scale), ``rows`` (the units that enter the fit), ``donors`` (K,) the donors of
    each state with an eligible unit, ``eligible`` (K,) the states of the fit, and ``fit`` (None with fewer than
    two eligible states)."""
    zeta: np.ndarray
    v: np.ndarray
    rows: np.ndarray
    donors: np.ndarray
    eligible: np.ndarray
    fit: stage2.Fit | None


def stage2_scale(values: np.ndarray, donor: np.ndarray, state: np.ndarray, K: int, scale: str) -> Scale:
    """The donor-state values of one scale and their fit (``cond.unit_statistic``, ``cond.donor_state_value``,
    ``cond.stage2``).

    ``values``: (n_units, 6), the rows of ``unit.pair_z``.  A unit has one label block and a donor one unit per
    state, so the unit statistic and the donor-state value are those of the block; both functions of the
    application are called all the same.  A state enters the fit with at least ``MIN_DONORS[scale]`` donors: 5 on
    L and L2 (``cond.l_scale_switch``), and 2 on O and D, the least that the CR2 covariance needs.
    """
    z, v, eligible = values[:, U.Z], values[:, U.V], values[:, U.ELIGIBLE] > 0
    zeta_r, v_r = U.unit_statistic(z[None, :], v[None, :], np.ones(1), eligible=eligible[None, :])
    zeta, var = (np.atleast_1d(a) for a in U.donor_state_value(np.atleast_1d(zeta_r)[None, :],
                                                               np.atleast_1d(v_r)[None, :]))
    has = ~np.isnan(zeta)
    donors = np.bincount(state[has], minlength=K)
    states = donors >= MIN_DONORS[scale]
    rows = has & states[state]
    fit = stage2.fit(zeta[rows], var[rows], state[rows], donor[rows]) if states.sum() >= 2 else None
    return Scale(zeta, var, rows, donors, states, fit)


def contrast_record(fit: stage2.Fit | None, k: int, floor: bool = True) -> dict:
    """The record fields of the contrast of state ``k`` (0-based code) against the unweighted mean of the fit's
    other states.  Without a fit, or when the state is not in it, the row is 'untestable'.  ``floor=False`` reads
    the test without the floor of 4 degrees of freedom (``sim.cond_j_min_size``, the rule cells with J = 4)."""
    if fit is None or k not in fit.states:
        return {"status": UNTESTABLE, "testable": 0}
    if not fit.ok:
        return {"status": f"failed fit: {fit.status}"}
    c = stage2.contrast(fit, k)
    out = {"estimate": c.delta, "se": c.se, "df": c.df, "testable": int(c.testable),
           "mu": float(fit.mu[int(np.searchsorted(fit.states, k))])}
    if c.ok:
        out |= {"decision": int(c.p < ALPHA), "p_value": c.p, "lo": c.lo, "hi": c.hi, "p_treat": c.p_treat}
    out["status"] = UNTESTABLE if floor and not c.testable else DECIDED if c.ok else NO_STATISTIC
    return out


def omnibus_record(fit: stage2.Fit | None) -> dict:
    """The record fields of the HTZ omnibus of equal state means; not testable below 4 denominator df."""
    if fit is None:
        return {"status": UNTESTABLE, "testable": 0}
    if not fit.ok:
        return {"status": f"failed fit: {fit.status}"}
    o = stage2.omnibus(fit)
    out = {"df": o.df2, "testable": int(o.testable)}
    exists = math.isfinite(o.p)
    if exists:
        out |= {"decision": int(o.p < ALPHA), "p_value": o.p}
    out["status"] = UNTESTABLE if not o.testable else DECIDED if exists else NO_OMNIBUS
    return out


def variance_sums(values: np.ndarray, n_cells: np.ndarray) -> dict:
    """Sums over the eligible units of one scale of z, z^2 and of the five variance estimates of D-var
    (``sim.cond_s0``: 'D-var ratios'; ``cond.diagnostics``: 'by detection, n, rho and scale'): the columns
    :data:`SUM_COLUMNS`.  The estimates that take a correlation use r = tanh(z), the clipped value."""
    e = values[:, U.ELIGIBLE] > 0
    z = values[e, U.Z]
    other = U.other_variances(np.tanh(z), n_cells[e])
    v = {"v_inv_n3": other["inv_n3"], "v_fieller": other["fieller"], "v_bonett_wright": other["bonett_wright"],
         "v_jackknife": values[e, U.V], "v_jackknife_raw": values[e, U.V_RAW]}
    return {"sum_z": float(z.sum()), "sum_z2": float(z @ z)} | {f"sum_{k}": float(np.sum(x)) for k, x in v.items()}


def state_means(sc: Scale) -> dict:
    """``mu_<k>``: the estimated mean of every state of the fit of one scale (states counted from 1); empty without
    a fit.  With them the bias and RMSE of mu-hat (``sim.cond_metrics``) can be computed for any state, not only
    for the tested one."""
    fit = sc.fit
    if fit is None or not fit.ok:
        return {}
    return {f"mu_{int(k) + 1}": float(m) for k, m in zip(fit.states, fit.mu)}


def m2_records(base: dict, sc: Scale, n_units: int, tested=(0,), free=False, sums: dict | None = None) -> list[dict]:
    """The rows of M2 on one scale: ``units``, the contrast of each state of ``tested`` and the omnibus.
    ``free``: the contrast of state 1 is read without the df floor.  ``sums``: further fields of the ``units`` row
    (:func:`state_means`, :func:`variance_sums`)."""
    fit = sc.fit
    units = {"unit": UNITS, "status": DECIDED, "n_units": n_units, "n_eligible": int((~np.isnan(sc.zeta)).sum()),
             "n_states": int(sc.eligible.sum()), "n_rows": int(sc.rows.sum()),
             "tau2": fit.tau2 if fit is not None and fit.ok else math.nan}
    units |= {f"donors_{k + 1}": int(d) for k, d in enumerate(sc.donors)}
    out = [base | units | (sums or {})]
    out += [base | {"unit": state_unit(k)} | contrast_record(fit, k, floor=not (free and k == 0)) for k in tested]
    out.append(base | {"unit": OMNIBUS} | omnibus_record(fit))
    return out


# ----------------------------------------------------------------------------
# Naive tests and comparators
# ----------------------------------------------------------------------------


def result_record(res: C.Result) -> dict:
    """The record fields of a comparator result: the core columns, ``n_used`` (``Result.n_units``: the donors of
    the fit for PB1 and CWB, the donors with both states for HKSJ, M3 and memento, the pooled cells for M1),
    ``n_draws`` and ``n_exceed`` (the resampling draws used and the exceedances among them; 0 without resampling)
    and, when the result has one, ``note`` (the reason of an 'untestable' row, the message of a failure)."""
    out = {"status": res.status, "p_value": res.p, "estimate": res.estimate, "se": res.se, "df": res.df,
           "n_used": int(res.n_units), "n_draws": int(res.n_draws), "n_exceed": int(res.n_exceed)}
    if res.reject is not None:
        out["decision"] = int(res.reject)
    if res.note:
        out["note"] = str(res.note)
    return out


def pooled_states(units: Units, analysis: str = "") -> tuple[list[int], list[N.Cells], list[N.Design]]:
    """The pooled cells of each state that has any (``cond.naive_methods``: all cells of the state's eligible
    blocks, pooled over donors), with the state codes and the design of each state for ``cond.size_formula``: the
    cells of each unit with its donor, and of each 10X run of a unit where the units have runs."""
    codes, cells, designs = [], [], []
    for k in range(units.K):
        c = units.cells(analysis, states=(k,))
        if not c["ya"].size:
            continue
        part = c["unit"] if c["run"] is None else 2 * c["unit"] + c["run"]
        _, first, n = np.unique(part, return_index=True, return_counts=True)
        codes.append(k)
        cells.append(N.Cells(c["ya"], c["yb"], c["lib"], donor=c["donor"], unit=c["unit"]))
        designs.append(N.Design(n=n, donor=c["donor"][first]))
    return codes, cells, designs


def formula_terms(designs: list[N.Design], k: int) -> dict:
    """The four terms of ``cond.size_formula`` for M0b of state ``k`` (position in ``designs``) that depend on the
    realised design only: V_test = ``sf_within`` and V_true = f ``sf_within`` + tau_run^2 ``sf_run`` +
    (tau^2 - tau_b^2) ``sf_donor`` + tau_b^2 ``sf_shared`` (``naive.variances`` is linear in f and the tau^2)."""
    w = np.full(len(designs), -1.0 / (len(designs) - 1))
    w[k] = 1.0
    return {"sf_within": N.variances(designs, w, f=1.0)[0],
            "sf_run": N.variances(designs, w, tau2_run=1.0, f=0.0)[1],
            "sf_donor": N.variances(designs, w, tau2_donor=1.0, f=0.0)[1],
            "sf_shared": N.variances(designs, w, tau2_donor=1.0, tau2_b=1.0, f=0.0)[1]}


def pooled_statistics(pooled: tuple) -> N.Pools | None:
    """The pooled correlations of the states of :func:`pooled_states`; None with fewer than two states."""
    return N.pool_statistics(pooled[1]) if len(pooled[0]) >= 2 else None


def naive_records(base: dict, pooled: tuple, tested=(0,), e5a: bool = False,
                  pools: N.Pools | None = None) -> list[dict]:
    """The rows of M0 or M0b (``base['method']``) for the states of ``tested``, at the unadjusted level alpha.  A
    state without cells, a single state and an M0 state below 50 cells are 'untestable'.  ``pools``: the result of
    :func:`pooled_statistics` for ``pooled``, when the caller has it (M0 and M0b of one replicate share it)."""
    codes, cells, designs = pooled
    m0 = base["method"] == "M0"
    if pools is None:
        pools = pooled_statistics(pooled)
    test = None
    if pools is not None:
        test = N.m0(pools) if m0 else N.m0b(pools)
    out = []
    for k in tested:
        rec = base | {"unit": state_unit(k)}
        if test is None or k not in codes:
            out.append(rec | {"status": UNTESTABLE})
            continue
        i = codes.index(k)
        rec |= {"estimate": float(test.estimate[i]), "se": float(test.se[i])}
        if test.tested[i]:
            rec |= {"status": DECIDED, "decision": int(test.reject[i]), "p_value": float(test.p[i])}
        else:
            rec["status"] = UNTESTABLE if m0 and pools.n[i] < N.M0_MIN_CELLS else NO_POOLED
        if m0 and e5a:
            rec |= dict(zip(E5A_COLUMNS, (float(x) for x in pools.e5a_other[i])))
        if not m0:
            rec |= formula_terms(designs, i)
        out.append(rec)
    return out


def run_split_records(base: dict, units: Units) -> list[dict]:
    """The simulated run-split placebo of ``sim.cond_run``: one row per unit of the dataset, run 0 against run 1
    (``naive.run_split``).  A unit whose runs do not both hold 50 cells and pass the detection rule is
    'untestable', and so is a unit that fails the block rules (its cells do not enter the test); a dataset without
    a unit gives no row.  The 10X run of every cell is needed."""
    if any(u.run is None for u in units.units):
        raise ValueError("the run-split placebo needs the 10X run of every cell")
    c = units.cells()
    split, row_of = None, {}
    if c["ya"].size:
        split = N.run_split(N.Cells(c["ya"], c["yb"], c["lib"], unit=c["unit"]), c["run"])
        row_of = {int(i): j for j, i in enumerate(split.unit)}
    out = []
    for i, u in enumerate(units.units):
        j = row_of.get(i)
        n_run = split.n[j] if j is not None else np.bincount(np.asarray(u.run, dtype=np.int64), minlength=2)[:2]
        rec = base | {"unit": f"donor {units.donor[i]} {state_unit(units.state[i])}",
                      "n_run0": int(n_run[0]), "n_run1": int(n_run[1])}
        if j is not None and split.test.tested[j]:
            rec |= {"status": DECIDED, "decision": int(split.test.reject[j]), "p_value": float(split.test.p[j]),
                    "estimate": float(split.test.estimate[j]), "se": float(split.test.se[j])}
        else:
            rec["status"] = UNTESTABLE
        out.append(rec)
    return out


def comparator_record(row, cell, r: int, units: Units, sc: Scale) -> dict:
    """The row of PB1, HKSJ, M3, CWB, M1 or memento: PB1 for state 1, the CWB omnibus, the others for state 1
    against state 2; ``sc`` is the scale-O stage 2 of the replicate."""
    zeta, v, state, donor = sc.zeta[sc.rows], sc.v[sc.rows], units.state[sc.rows], units.donor[sc.rows]
    method = row.method
    if method == "PB1":
        if sc.fit is None:
            return {"unit": state_unit(0), "status": UNTESTABLE, "testable": 0}
        res = C.pb1(zeta, state, donor, 0)
        rec = result_record(res)
        if res.status == UNTESTABLE:                    # state 1 is not in the fit, as for M2
            rec["testable"] = 0
        elif math.isfinite(res.df):                     # the contrast exists: the floor of 4 degrees of freedom
            rec["testable"] = int(res.testable)
            if not res.testable:
                rec["status"] = UNTESTABLE
        return {"unit": state_unit(0)} | rec
    if method == "CWB":
        if sc.fit is None:
            return {"unit": OMNIBUS, "status": UNTESTABLE}
        return {"unit": OMNIBUS} | result_record(C.cwb(sc.fit, common.rng(cell.stream(r, "cwb"))))
    if method == "HKSJ":
        return {"unit": PAIR} | result_record(C.hksj(zeta, v, state, donor, 0, 1))
    if method == "M3":
        return {"unit": PAIR} | result_record(C.m3(zeta, v, state, donor, 0, 1, common.rng(cell.stream(r, "m3"))))
    c = units.cells(states=(0, 1))
    if method == "M1":
        res = C.m1(c["ya"], c["yb"], c["lib"], c["state"], 0, 1, common.rng(cell.stream(r, "m1")))
        return {"unit": PAIR} | result_record(res)
    if method == "memento":
        rest = np.maximum(c["lib"] - c["ya"] - c["yb"], 0.0)      # the rest of the non-dominant library
        counts = np.column_stack([c["ya"], c["yb"], rest])
        res = C.memento_test(counts, c["state"], c["donor"], 0, 1, cell.stream(r, "memento"))
        return {"unit": PAIR, "size_genes": res.info.get("size_genes", MEMENTO_SIZE_GENES)} | result_record(res)
    raise ValueError(f"no analysis for the design row {method!r}")


# ----------------------------------------------------------------------------
# A replicate
# ----------------------------------------------------------------------------


def dataset_record(dataset) -> dict:
    """The row of the dataset itself: its units and cells and the unit redraws of the generator."""
    info = dataset.info or {}
    return {"method": DATASET, "unit": "", "scale": "", "analysis": "", "status": DECIDED,
            "n_units": len(dataset.units), "n_cells": int(sum(u.block.n_cells for u in dataset.units)),
            "redraws": info.get("redraws", math.nan), "absent": info.get("absent", math.nan)}


def _cell_level(cell, r: int, dataset) -> list[dict]:
    """S0, S1, S2, S2b, S3 and the compositional, run and misspecification arms."""
    plan = cell.rows_at(r)
    out = [dataset_record(dataset)]
    if not plan:
        return out
    units = Units(cell, r, dataset)
    tested = TESTED_STATES.get(cell.scenario, (0,))
    scale_o: dict[str, Scale] = {}
    pooled: dict[str, tuple] = {}
    pools: dict[str, N.Pools | None] = {}
    for analysis in dict.fromkeys(row.analysis for row in plan):
        rows = [row for row in plan if row.analysis == analysis]
        scales = [row.scale for row in rows if row.method.startswith("M2-")]
        values = units.values(analysis, "D" in scales, "L" in scales, "L2" in scales)
        scale_o[analysis] = stage2_scale(values["O"], units.donor, units.state, units.K, "O")
        for row in rows:
            base = {"method": row.method, "scale": row.scale, "analysis": analysis}
            if row.method.startswith("M2-"):
                sc = scale_o[analysis] if row.scale == "O" else \
                    stage2_scale(values[row.scale], units.donor, units.state, units.K, row.scale)
                free = row.has_role(D.J_MIN, "rung") and cell.value("J") == 4
                extra = state_means(sc)
                if cell.scenario == "s0":               # D-var of S0, on every scale of the replicate
                    extra |= variance_sums(values[row.scale], units.n)
                out += m2_records(base, sc, len(units), tested, free, extra)
            elif row.method in ("M0", "M0b"):
                if analysis not in pooled:              # the pools serve M0 and M0b of the replicate
                    pooled[analysis] = pooled_states(units, analysis)
                    pools[analysis] = pooled_statistics(pooled[analysis])
                out += naive_records(base, pooled[analysis], tested, e5a=cell.scenario == "s2", pools=pools[analysis])
            elif row.method == D.RUN_SPLIT:
                out += run_split_records(base, units)
            else:
                out.append(base | comparator_record(row, cell, r, units, scale_o[analysis]))
    return out


def _dvar(cell, r: int, dataset) -> list[dict]:
    """The D-var unit study (``sim.cond_dvar``): the z of one block and its five variance estimates per scale."""
    if len(dataset.units) > 1:
        raise ValueError("a D-var replicate holds one block")
    out = [dataset_record(dataset)]
    scales = [row.scale for row in cell.rows_at(r) if row.method == D.DVAR]
    block = dataset.units[0].block if dataset.units else None
    values = None
    if scales and block is not None and block_passes(block):
        groups = U.jackknife_groups(block.n_cells, common.rng(cell.stream(r, "jk")))
        raw = block.raw_counts
        values = U.pair_z(block.counts[0], block.counts[1], block.lib, groups, raw[0], raw[1], block.raw_lib,
                          "D" in scales, "L" in scales)
    for scale in scales:
        rec = {"method": D.DVAR, "unit": BLOCK, "scale": scale, "analysis": "", "status": UNTESTABLE,
               "n_cells": 0 if block is None else block.n_cells}
        row = None if values is None else values[U.KERNEL_SCALES.index(scale)]
        if row is not None and row[U.ELIGIBLE] > 0:
            other = U.other_variances(math.tanh(row[U.Z]), block.n_cells)
            rec |= {"status": DECIDED, "estimate": float(row[U.Z]), "se": math.sqrt(row[U.V]),
                    "v_inv_n3": float(other["inv_n3"]), "v_fieller": float(other["fieller"]),
                    "v_bonett_wright": float(other["bonett_wright"]), "v_jackknife": float(row[U.V]),
                    "v_jackknife_raw": float(row[U.V_RAW])}
        out.append(rec)
    return out


# scenario token -> function (cell, r, dataset) -> rows; the modules of S4a, S4b, S5 and S6 add theirs
ANALYSERS: dict[str, Callable] = {s: _cell_level for s in ("s0", "s1", "s2", "s2b", "s3", "comp", "run", "misspec")}
ANALYSERS["dvar"] = _dvar


def analyse(cell, r: int, dataset, truth=None) -> list[dict]:
    """The record rows of replicate ``r`` of a design cell: every row of ``cell.rows_at(r)``, and the row of the
    dataset.

    ``dataset``: the replicate dataset (``generator.Dataset``: ``units`` with ``donor``, ``state``, ``block`` and
    the per-cell arrays of their scenario, ``K`` and ``info``).  ``truth`` is not read: the tables compare the
    stored estimates and interval limits with the truths.  Each row holds its ``replicate``.
    """
    fn = ANALYSERS.get(cell.scenario)
    if fn is None:
        raise ValueError(f"no analysis for the scenario {cell.scenario!r} in this module")
    rows = fn(cell, int(r), dataset)
    for row in rows:
        row["replicate"] = int(r)
    return rows
