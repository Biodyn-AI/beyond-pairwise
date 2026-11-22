"""S4b of the C1 simulation study: multiplicity at the scale of the application, simulated at summary level.

The scenario runs on the real incidence of the edge set E1 at the provisional donor minimum J*: every edge with its
eligible edge-states, donors, units and passing label blocks (one-gene and design quantities,
``sagmb.sim.cond.inputs.s4b_incidence``).  No count is simulated and no expression value is read: a replicate draws
one Fisher-z value per edge and unit, an estimate of its variance, and analyses them as the application analyses its
unit values (donor-state value, stage 2, two-stage screen) on scale O.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``):

* ``sim.cond_s4b``: unit values zeta_r = mu_ek + b_ej + u_ejk + eps_r with v_r = sum_l w_l^2 1.06 / (n_l - 3),
  eps_r = sqrt(v_r) (sqrt(0.3) F_a,r + sqrt(0.3) G_b,r + sqrt(0.4) E_e,r),
  u_ejk = (0.05 / sqrt 2) (sqrt(0.3) F'_a,jk + sqrt(0.3) G'_b,jk + sqrt(0.4) E'_e,jk) and b_ej the same structure
  per donor, where F, G and E are standard normals shared by every edge of TF a (F) or of target b (G) in that unit,
  donor-state or donor; the stage-2 input variance v-hat_r = max(sum_l w_l^2 / (n_l - 3), kappa_r v_r X_r / 19),
  X_r ~ chi^2_19 on the stream ``<data stream>.vhat``, kappa_r = [sum_l w_l^2 kappa_l / (n_l - 3)] /
  [sum_l w_l^2 / (n_l - 3)], kappa_l the scale-O D-var ratio of the grouped jackknife before its floor in the
  ``sim.cond_dvar`` cell with rho = 0 nearest to the block in |log n - log n_l|, then in
  max(|d_a - d_TF,l|, |d_b - d_target,l|), ties to the smaller ratio; truths T0 (every mu = 0), T1 (20% of the
  edges with one uniformly drawn eligible state at mu = +-0.05), T2 = T1 plus 5% and T3 = T1 plus 10% of the
  edges with one state at mu = +-0.2 or +-0.3 in equal shares, disjoint edge draws on ``<data stream>.truth``;
  the metrics and their intervals; the companion table ``sim_cond_s4b_fdp``.
* ``sim.cond_dvar`` (the kappa_l), ``sim.cond_taucal`` (tau = 0.05 is the SD of b + u), ``sim.cond_generator`` and
  ``sim.streams`` (stream labels), ``sim.cond_sequencing`` and ``sim.design_inputs`` (what the scenario reads).
* ``cond.donor_state_value`` (equal weights per tissue), ``cond.stage2`` (``stage2.fit_many``),
  ``cond.screen_multiplicity`` (``multiplicity.screen``, ``multiplicity.point_null``).
* ``cond.fdr_claim_rule`` and ``sim.switch_register`` (entry 3, input and companion tables): the counts that the
  rule reads; a replicate whose analysis failed counts as an event.
* ``shared.mc_interval``: FWER with the Clopper-Pearson interval where every hypothesis of a family is null,
  otherwise the mean of the per-replicate FDP with the replicate-bootstrap percentile interval; a rate pooled over
  the tests of a replicate (power) with the Korn-Graubard interval; ``sim.cond_metrics`` (table ``sim_cond_fdr``).

Entry points: :func:`prepare`, :func:`replicate`, :func:`tables`.

Order of the draws of replicate r.  On ``<data stream>.truth``: a permutation of the edges, whose first entries
are the sub-margin edges and whose next entries are the edges with a large effect; one uniform per shifted edge
(its state); one fair coin per shifted edge (the sign); one more coin when the number of large effects is odd.  On
the data stream, standard normals in this order: F (TFs x units), G (targets x units), E (one per edge and unit);
F' (TFs x donor-states), G' (targets x donor-states), E' (one per edge and donor-state); F'' (TFs x donors), G''
(targets x donors), E'' (one per edge and donor).  On ``<data stream>.vhat``: one chi-square value per edge and
unit.

Records of a replicate (``sagmb.sim.store``), all with method ``M2-O`` and scale ``O`` except the first:

* ``dataset``: the sizes of the replicate (edges, edge-states, stage-2 rows, testable contrasts, selections).
* unit ``meaningful``, ``stage1`` and ``point_null``, one row per family: ``V`` (false calls), ``D`` (calls),
  ``fdp`` = V / max(D, 1), ``n_family`` (hypotheses), ``n_null`` (true nulls among them) and ``decision`` (1 when
  V >= 1).  The status is 'decided', or the failure reason when the analysis of an edge failed.  Truth flags: a
  meaningful hypothesis (a testable contrast) is null when |delta_ek| <= m; a stage-1 hypothesis (an edge with a
  testable contrast) is null when max_k |delta_ek| <= m over every eligible state of the edge, testable or not,
  as the key writes it; a point-null hypothesis is null when no state of the edge is shifted.
* unit ``power <family> <effect> <band>``: ``n_alt`` false null hypotheses of that family, effect size and
  donor-count band, and ``n_called`` of them called; written where ``n_alt`` > 0.

Readings, where the texts are silent: one chi-square value per edge and unit; the shares 20%, 5% and 10% of the
edges are rounded half up and the truth is drawn anew in each replicate; half of the large effects are 0.2 and
half 0.3, an odd one by a fair coin; power is counted over the false null hypotheses in a family, by the true
|delta| of the contrast (meaningful calls) or the |mu| of the edge's shifted state (selections, point-null family)
and by the donor-count band of ``sim.cond_s5`` of that edge-state, also where the shifted state of a selected edge
is not testable; a replicate with an edge whose analysis failed is a failed replicate: its family rows keep the
counts over the other edges, and the tables give it FDP = 1.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from sagmb import common
from sagmb.cond import multiplicity as M
from sagmb.cond import stage2
from sagmb.cond import unit as U
from sagmb.sim import intervals, labels, summary
from sagmb.sim.cond import design as D
from sagmb.sim.cond import inputs as I
from sagmb.sim.cond import tables as TB
from sagmb.sim.cond.s5 import band_index, donor_bands
from sagmb.sim.store import DECIDED, Store

SCENARIO = "s4b"
METHOD, SCALE = "M2-O", "O"
TAU = 0.05                              # scale-O SD of b + u (sim.cond_taucal)
SHARE_GENE, SHARE_EDGE = 0.3, 0.4       # variance shares: TF and target (0.3 each), edge-specific (0.4)
FIELLER = 1.06                          # v_r = sum_l w_l^2 1.06 / (n_l - 3)
CHI_DF = U.G - 1                        # X_r ~ chi^2_19: the 19 degrees of freedom of the 20-group jackknife
SUB_PERCENT = 20                        # T1: 20% of the edges at the sub-margin effect
MU_SUB = 0.05
LARGE_PERCENT = {"T2": 5, "T3": 10}     # further edges with a large effect
MU_LARGE = (0.2, 0.3)                   # in equal shares
FAMILIES = ("meaningful", "stage1", "point_null")
FAMILY_LABEL = {"meaningful": "meaningful calls", "stage1": "stage-1 selections",
                "point_null": "point-null HTZ BH"}
RULE_FAMILIES = ("meaningful", "point_null")            # the families that cond.fdr_claim_rule reads
KAPPA_ESTIMATE = D.DVAR_ESTIMATES[-1]                   # 'jackknife before floor'
TIE_TOL = 1e-12                         # distances within this are ties of the D-var match
ENTRY = 3                               # sim.switch_register entry of cond.fdr_claim_rule
TABLE, COMPANION, SWITCH = D.TABLES[SCENARIO], "sim_cond_s4b_fdp", "switch_inputs"
FDP_COLUMNS = ["cell_id", "replicate", "method", "family", "V_r", "D_r", "FDP_r", "status"]
SWITCH_COLUMNS = TB.COLUMNS[TB.SWITCH] + ["n_tests"]
COLUMNS = ["scenario", "cell_id", "method", "scale", "unit", "class", "role", "family", "metric", "effect", "band",
           "R", "n_decided", "n_untestable", "n_failed", "n_events", "failures", "n", "x", "rate", "lo", "hi",
           "interval", "label_kind", "label", "fwer", "fwer_lo", "fwer_hi", "V_mean", "D_mean", "n_family_mean",
           "n_null_mean", "n_tests", "clusters", "design_effect", "boot_lo", "boot_hi", "j_star", "n_edges",
           "n_edge_states", "n_rows", "n_shift_sub", "n_shift_large", "testable_fraction", "tau", "kappa_min",
           "kappa_median", "kappa_max"]
INTEGERS = ("R", "n_decided", "n_untestable", "n_failed", "n_events", "n", "x", "n_tests", "clusters", "j_star",
            "n_edges", "n_edge_states", "n_rows", "n_shift_sub", "n_shift_large")


def delta_classes(m: float = M.M_FISHER_Z) -> tuple[float, ...]:
    """The true |delta| of the false interval nulls that the truths produce: a state at |mu| among K_e states has
    |delta| = |mu|, and each other state |mu| / (K_e - 1), which exceeds m only for 0.3 / 2 (0.2 and 0.3 at
    K_e = 2 are the single test of the edge)."""
    out = set()
    for mu in MU_LARGE:
        q = 1
        while mu / q > m + M.NULL_TOL:
            out.add(mu / q)
            q += 1
    return tuple(sorted(out))


def shifted_counts(name: str, n_edges: int) -> tuple[int, int]:
    """``(sub-margin edges, edges with a large effect)`` of the truth cell ``name``: the shares of ``n_edges``
    rounded half up (20%; 5% in T2 and 10% in T3)."""
    def half_up(percent: int) -> int:
        return (2 * n_edges * percent + 100) // 200

    if name == "T0":
        return 0, 0
    if name not in ("T1", "T2", "T3"):
        raise ValueError(f"not a truth cell of S4b: {name!r}")
    return half_up(SUB_PERCENT), half_up(LARGE_PERCENT.get(name, 0))


def all_null(name: str, family: str) -> bool:
    """True where every hypothesis of the family is null in the truth cell: every family in T0, and the meaningful
    and stage-1 families in T1; the realised FDR is then the FWER (``sim.cond_s4b``)."""
    return name == "T0" or (name == "T1" and family != "point_null")


# ----------------------------------------------------------------------------
# kappa: the D-var ratio of the unfloored jackknife (sim.cond_dvar)
# ----------------------------------------------------------------------------


def _store(root, cell) -> Store:
    """The record store of a cell.  ``root`` is the folder of the C1 simulation outputs (``<OUT>/sim/cond``); the
    store adds the component folder itself."""
    return Store(Path(root).parent, cell.stem)


def stored(cell, root) -> int:
    """The number of replicates r < R of a cell that its store holds."""
    done = _store(root, cell).done()
    return sum(1 for r in range(cell.R) if r in done)


def dvar_cells() -> tuple:
    """The 28 D-var cells with rho = 0."""
    return tuple(c for c in D.cells("dvar") if c.value("rho") == 0)


def dvar_ratios(root) -> pd.DataFrame:
    """The scale-O ratios of the unfloored jackknife of the rho = 0 cells from their stored records under
    ``root``, as rows of the D-var summary table (scenario, cell_id, method, scale, ratio): the mean of the
    variance estimate over the Monte Carlo variance of z (``tables.variance_ratio``), over the replicates in
    which the block is eligible."""
    rows = []
    for cell in dvar_cells():
        if stored(cell, root) != cell.R:
            raise FileNotFoundError(f"the D-var cell {cell.cell_id} is not complete under {root}")
        rec = _store(root, cell).read(columns=["replicate", "method", "scale", "status", "estimate",
                                               "v_jackknife_raw"])
        rec = rec[(rec["replicate"] < cell.R) & (rec["method"] == D.DVAR) & (rec["scale"] == SCALE)
                  & (rec["status"] == DECIDED)]
        values = np.column_stack([rec["v_jackknife_raw"].to_numpy(float), rec["estimate"].to_numpy(float)])
        rows.append({"scenario": "dvar", "cell_id": cell.cell_id, "method": KAPPA_ESTIMATE, "scale": SCALE,
                     "ratio": TB.variance_ratio(values) if len(values) >= 2 else math.nan})
    return pd.DataFrame(rows)


def dvar_summary(root, varcal=None) -> pd.DataFrame:
    """The stored summary of the D-var study: ``varcal`` (the table ``sim_cond_varcal`` as a DataFrame or the
    path of its CSV file) when given; otherwise the ratios of the stored D-var records under ``root``; otherwise
    the table written to ``common.TABLES``."""
    if isinstance(varcal, pd.DataFrame):
        return varcal
    if varcal is not None:
        return pd.read_csv(varcal, float_precision="round_trip")
    try:
        return dvar_ratios(root)
    except FileNotFoundError:
        path = common.TABLES / "sim_cond_varcal.csv"
        if not path.exists():
            raise FileNotFoundError("S4b needs the D-var summary: neither complete D-var records under "
                                    f"{root} nor {path}") from None
        return pd.read_csv(path, float_precision="round_trip")


def kappa_cells(varcal: pd.DataFrame, calibration) -> pd.DataFrame:
    """The rho = 0 cells of ``sim.cond_dvar`` with what the match of a label block needs: ``n``, the detection
    pair ``d_a``, ``d_b`` (the low and median pairs from the calibration table) and ``ratio``, the scale-O ratio
    of the grouped jackknife before its floor (the kappa of the cell)."""
    t = varcal[(varcal["scenario"] == "dvar") & (varcal["scale"] == SCALE) & (varcal["method"] == KAPPA_ESTIMATE)]
    ratio = dict(zip(t["cell_id"].astype(str), t["ratio"].astype(float)))
    rows = []
    for cell in dvar_cells():
        value = ratio.get(cell.cell_id, math.nan)
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"the D-var summary has no ratio of the unfloored jackknife for {cell.cell_id}")
        d = D.dvar_detections(cell) or calibration.pair(cell.value("pair"))
        rows.append({"cell_id": cell.cell_id, "n": int(cell.value("n")), "d_a": float(d[0]), "d_b": float(d[1]),
                     "ratio": value})
    return pd.DataFrame(rows)


def block_kappa(n, d_tf, d_target, cells: pd.DataFrame, chunk: int = 1 << 17) -> np.ndarray:
    """kappa_l of label blocks with ``n`` in-cap cells and in-cap detections ``d_tf`` and ``d_target`` of the two
    genes: the ratio of the cell of ``cells`` nearest in |log n - log n_l|, then in
    max(|d_a - d_TF,l|, |d_b - d_target,l|), ties to the smaller ratio (``sim.cond_s4b``)."""
    n = np.asarray(n, dtype=float)
    d_tf, d_target = np.asarray(d_tf, dtype=float), np.asarray(d_target, dtype=float)
    log_n = np.log(cells["n"].to_numpy(float))
    d_a, d_b, ratio = (cells[c].to_numpy(float) for c in ("d_a", "d_b", "ratio"))
    out = np.empty(n.shape)
    for lo in range(0, n.size, chunk):
        sl = slice(lo, lo + chunk)
        by_n = np.abs(log_n[None, :] - np.log(n[sl])[:, None])
        near = by_n <= by_n.min(axis=1, keepdims=True) + TIE_TOL
        by_d = np.where(near, np.maximum(np.abs(d_a[None, :] - d_tf[sl][:, None]),
                                         np.abs(d_b[None, :] - d_target[sl][:, None])), np.inf)
        nearest = by_d <= by_d.min(axis=1, keepdims=True) + TIE_TOL
        out[sl] = np.where(nearest, ratio[None, :], np.inf).min(axis=1)
    return out


# ----------------------------------------------------------------------------
# Context: the incidence as index arrays
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Context:
    """What a replicate of S4b needs, computed once (:func:`prepare`).

    Sizes: ``n_edges``, TFs, targets, units, donor-states and donors of the design.  Edge-states (the order of
    the incidence: by edge, then by state code): ``es_ptr``, ``es_edge``, ``es_donors``, ``es_band`` (index into
    ``bands``, the donor-count bands of ``sim.cond_s5``), ``edge_k`` (K_e).  Unit rows (one per edge-state and
    unit): ``row_ds`` (its stage-2 row), ``row_f`` and ``row_g`` (index of its TF and unit, and of its target and
    unit, in the shared draws), ``row_sd`` = sqrt(v_r), ``row_v0`` = sum_l w_l^2 / (n_l - 3) and ``row_kv`` =
    kappa_r v_r / 19.  Stage-2 rows (one per edge-state and donor, by edge): ``ds_es``, ``ds_f``, ``ds_g``,
    ``ds_ed`` (its edge-donor pair), ``ds_t`` (units T_jk), ``ds_state``, ``ds_donor`` and ``edge_ptr``.
    Edge-donor pairs: ``ed_f``, ``ed_g``.  ``kappa``: the D-var cells with their ratios; ``kappa_row``: kappa_r.
    ``rows``: the D-var cells and the sizes of the design as rows for the calibration table (quantity, value,
    source, derivation).  ``skipped``: the cells that :func:`tables` left out, ``(cell label, replicates stored,
    R)``.
    """
    j_star: int
    n_edges: int
    n_tf: int
    n_target: int
    n_units: int
    n_donor_states: int
    n_donors: int
    es_ptr: np.ndarray
    es_edge: np.ndarray
    es_donors: np.ndarray
    es_band: np.ndarray
    edge_k: np.ndarray
    bands: tuple
    row_ds: np.ndarray
    row_f: np.ndarray
    row_g: np.ndarray
    row_sd: np.ndarray
    row_v0: np.ndarray
    row_kv: np.ndarray
    ds_es: np.ndarray
    ds_f: np.ndarray
    ds_g: np.ndarray
    ds_ed: np.ndarray
    ds_t: np.ndarray
    ds_state: np.ndarray
    ds_donor: np.ndarray
    edge_ptr: np.ndarray
    ed_f: np.ndarray
    ed_g: np.ndarray
    kappa: pd.DataFrame
    kappa_row: np.ndarray
    rows: list = field(default_factory=list)
    skipped: list = field(default_factory=list)

    @property
    def n_edge_states(self) -> int:
        return len(self.es_edge)

    @property
    def n_rows(self) -> int:
        return len(self.ds_es)


def build(inc: I.Incidence, cells: pd.DataFrame) -> Context:
    """The context of an incidence and of the D-var cells ``cells`` (:func:`kappa_cells`)."""
    n_edges, n_es, n_rows = inc.n_edges, len(inc.es_state), len(inc.row_unit)
    es_edge = np.repeat(np.arange(n_edges), np.diff(inc.es_ptr))
    edge_k = np.diff(inc.es_ptr).astype(np.int64)
    if edge_k.min(initial=2) < 2:
        raise ValueError("an edge of E1 has at least two eligible states")
    same = es_edge[1:] == es_edge[:-1]
    if np.any(inc.es_state[1:][same] <= inc.es_state[:-1][same]):
        raise ValueError("the edge-states of an edge must be in increasing order of their state code")
    n_units, n_ds_codes, n_donors = inc.blocks.n_units, inc.blocks.n_donor_states, len(inc.blocks.donors)
    row_es = np.repeat(np.arange(n_es), np.diff(inc.row_ptr))
    row_edge = es_edge[row_es]
    tf, target = inc.edge_tf.astype(np.int64), inc.edge_target.astype(np.int64)
    # kappa_r and the two variance terms of a unit row
    of_row = np.repeat(np.arange(n_rows), np.diff(inc.blk_ptr))
    term = inc.blk_w ** 2 / (inc.blk_n - 3.0)
    v0 = np.bincount(of_row, weights=term, minlength=n_rows)
    kappa_l = block_kappa(inc.blk_n, inc.blk_d_tf, inc.blk_d_target, cells)
    kappa_row = np.bincount(of_row, weights=term * kappa_l, minlength=n_rows) / v0
    v = FIELLER * v0
    # stage-2 rows: one per edge-state and donor; edge-donor pairs
    donor = inc.row_donor.astype(np.int64)
    key, row_ds = np.unique(row_es * n_donors + donor, return_inverse=True)
    ds_es, ds_donor = key // n_donors, key % n_donors
    ds_edge = es_edge[ds_es]
    first = np.zeros(len(key), dtype=np.int64)
    first[row_ds[::-1]] = np.arange(n_rows)[::-1]                  # the first unit row of each stage-2 row
    _, ds_ed = np.unique(ds_edge * n_donors + ds_donor, return_inverse=True)
    ed_first = np.zeros(int(ds_ed.max()) + 1 if len(ds_ed) else 0, dtype=np.int64)
    ed_first[ds_ed[::-1]] = np.arange(len(key))[::-1]
    ed_edge, ed_donor = ds_edge[ed_first], ds_donor[ed_first]
    ds_code = inc.row_donor_state.astype(np.int64)[first]          # global donor-state code of the stage-2 row
    bands = donor_bands(inc.j)
    return Context(
        j_star=int(inc.j), n_edges=n_edges, n_tf=int(inc.n_tf), n_target=int(inc.n_target), n_units=int(n_units),
        n_donor_states=int(n_ds_codes), n_donors=int(n_donors), es_ptr=inc.es_ptr.astype(np.int64), es_edge=es_edge,
        es_donors=inc.es_donors.astype(np.int64), es_band=band_index(inc.es_donors, bands), edge_k=edge_k,
        bands=bands, row_ds=row_ds.astype(np.int64),
        row_f=tf[row_edge] * n_units + inc.row_unit, row_g=target[row_edge] * n_units + inc.row_unit,
        row_sd=np.sqrt(v), row_v0=v0, row_kv=kappa_row * v / CHI_DF, ds_es=ds_es,
        ds_f=tf[ds_edge] * n_ds_codes + ds_code, ds_g=target[ds_edge] * n_ds_codes + ds_code, ds_ed=ds_ed,
        ds_t=np.bincount(row_ds, minlength=len(key)).astype(float), ds_state=inc.es_state.astype(np.int64)[ds_es],
        ds_donor=ds_donor, edge_ptr=np.concatenate(([0], np.cumsum(np.bincount(ds_edge, minlength=n_edges)))),
        ed_f=tf[ed_edge] * n_donors + ed_donor, ed_g=target[ed_edge] * n_donors + ed_donor, kappa=cells,
        kappa_row=kappa_row, rows=_rows(inc, cells, kappa_row, len(key)))


def _rows(inc: I.Incidence, cells: pd.DataFrame, kappa_row: np.ndarray, n_rows: int) -> list[dict]:
    """The design values of S4b as rows of the calibration table: the sizes of the incidence, the kappa of each
    D-var cell and the range of kappa_r over the unit rows."""
    def row(quantity: str, value, derivation: str) -> dict:
        return {"quantity": f"s4b.{quantity}", "value": float(value), "source": "calibration",
                "derivation": derivation}

    out = [row("j", inc.j, "donor threshold of E1 in the incidence"), row("n_edges", inc.n_edges, "edges of E1"),
           row("n_edge_states", len(inc.es_state), "eligible edge-states"),
           row("n_units", len(inc.row_unit), "unit values (one per edge-state and unit)"),
           row("n_rows", n_rows, "stage-2 rows (one per edge-state and donor)")]
    out += [row(f"kappa.{c}", v, "scale-O D-var ratio of the grouped jackknife before its floor")
            for c, v in zip(cells["cell_id"], cells["ratio"])]
    out += [row(f"kappa_r.{name}", f(kappa_row), f"{name} of kappa_r over the unit values")
            for name, f in (("min", np.min), ("median", np.median), ("max", np.max))]
    return out


def prepare(calibration, root, j_star: int | None = None, *, src=None, incidence: I.Incidence | None = None,
            varcal=None) -> Context:
    """Everything that S4b computes once: the incidence of E1 at ``j_star`` as index arrays and the kappa of every
    unit row from the stored summary of the D-var study.

    ``calibration``: the calibration table (the low and median detection pairs of the D-var cells).  ``root``:
    the folder of the C1 simulation outputs; the D-var cells used are written to ``root/work/s4b_kappa.csv``.
    ``incidence`` and ``varcal`` replace the stored incidence and the stored D-var summary (:func:`dvar_summary`).
    The truths are drawn per replicate on ``<data stream>.truth``; nothing here draws a random number.
    """
    if incidence is None:
        if j_star is None:
            raise ValueError("S4b runs on E1 at the provisional J*: pass j_star")
        incidence = I.s4b_incidence(int(j_star), src)
    elif j_star is not None and int(j_star) != incidence.j:
        raise ValueError(f"the incidence is that of J = {incidence.j}, not of J* = {j_star}")
    cells = kappa_cells(dvar_summary(root, varcal), calibration)
    work = Path(root) / "work"
    work.mkdir(parents=True, exist_ok=True)
    tmp = work / f"_tmp.{os.getpid()}.s4b_kappa.csv"
    cells.to_csv(tmp, index=False, float_format="%.17g", lineterminator="\n")
    os.replace(tmp, work / "s4b_kappa.csv")
    return build(incidence, cells)


# ----------------------------------------------------------------------------
# A replicate: truth, unit values, analysis
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Truth:
    """The truth of a replicate: ``mu`` and the true contrasts ``delta`` per edge-state (state k against the
    unweighted mean of the edge's other eligible states); per edge ``shift``, the |mu| of its shifted state (0
    without one), and ``shift_es``, that edge-state (-1 without one)."""
    mu: np.ndarray
    delta: np.ndarray
    shift: np.ndarray
    shift_es: np.ndarray


def contrasts(mu: np.ndarray, es_edge: np.ndarray, edge_k: np.ndarray) -> np.ndarray:
    """delta_ek = mu_ek - (K_e - 1)^-1 sum_{l != k} mu_el for every edge-state."""
    total = np.bincount(es_edge, weights=mu, minlength=len(edge_k))
    k = edge_k[es_edge]
    return (k * mu - total[es_edge]) / (k - 1.0)


def draw_truth(cell, r: int, c: Context) -> Truth:
    """The truth of replicate ``r`` of a truth cell, drawn on ``<data stream>.truth`` (nothing is drawn in T0)."""
    mu = np.zeros(c.n_edge_states)
    shift = np.zeros(c.n_edges)
    shift_es = np.full(c.n_edges, -1, dtype=np.int64)
    n_sub, n_large = shifted_counts(cell.cell_id, c.n_edges)
    if n_sub + n_large:
        rng = common.rng(cell.stream(r, "truth"))
        edges = rng.permutation(c.n_edges)[: n_sub + n_large]      # disjoint: sub-margin first, then large
        k = np.minimum((rng.random(len(edges)) * c.edge_k[edges]).astype(np.int64), c.edge_k[edges] - 1)
        sign = 1.0 - 2.0 * rng.integers(0, 2, len(edges))
        size = np.full(len(edges), MU_SUB)
        half = n_large // 2
        size[n_sub:n_sub + half] = MU_LARGE[0]
        size[n_sub + half:n_sub + 2 * half] = MU_LARGE[1]
        if n_large % 2:
            size[-1] = MU_LARGE[int(rng.integers(0, 2))]
        es = c.es_ptr[edges] + k
        mu[es], shift[edges], shift_es[edges] = sign * size, size, es
    return Truth(mu, contrasts(mu, c.es_edge, c.edge_k), shift, shift_es)


def structure(rng: np.random.Generator, n_tf: int, n_target: int, n_cols: int, idx_f: np.ndarray,
              idx_g: np.ndarray, parts: bool = False):
    """One level of the dependence structure: sqrt(0.3) F_a + sqrt(0.3) G_b + sqrt(0.4) E_e, with F a standard
    normal per TF and column (unit, donor-state or donor), G per target and column and E one per entry; ``idx_f``
    and ``idx_g`` give the (TF, column) and (target, column) of each entry.  ``parts``: the three terms."""
    f = rng.standard_normal(n_tf * n_cols)[idx_f]
    g = rng.standard_normal(n_target * n_cols)[idx_g]
    e = rng.standard_normal(len(idx_f))
    if parts:
        return f, g, e
    f *= math.sqrt(SHARE_GENE)
    f += math.sqrt(SHARE_GENE) * g
    f += math.sqrt(SHARE_EDGE) * e
    return f


def variance_estimate(v0: np.ndarray, kv: np.ndarray, x: np.ndarray) -> np.ndarray:
    """v-hat_r = max(sum_l w_l^2 / (n_l - 3), kappa_r v_r X_r / 19): ``v0`` the floor, ``kv`` = kappa_r v_r / 19."""
    return np.maximum(v0, kv * x)


def donor_state_values(c: Context, mu: np.ndarray, b: np.ndarray, u: np.ndarray, eps: np.ndarray,
                       v_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(zeta_jk, v_jk)`` of every stage-2 row from the unit rows, by ``cond.donor_state_value`` with equal
    weights per tissue: the mean of the T_jk unit values mu_ek + b_ej + u_ejk + eps_r, and sum v-hat_r / T_jk^2."""
    zeta = mu[c.ds_es] + b[c.ds_ed] + u + np.bincount(c.row_ds, weights=eps, minlength=c.n_rows) / c.ds_t
    return zeta, np.bincount(c.row_ds, weights=v_hat, minlength=c.n_rows) / c.ds_t ** 2


def draw_values(cell, r: int, c: Context, mu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The stage-2 input of replicate ``r``: the donor-state values and their estimated variances."""
    rng = common.rng(cell.label(r))
    eps = structure(rng, c.n_tf, c.n_target, c.n_units, c.row_f, c.row_g)
    eps *= c.row_sd
    u = structure(rng, c.n_tf, c.n_target, c.n_donor_states, c.ds_f, c.ds_g) * (TAU / math.sqrt(2.0))
    b = structure(rng, c.n_tf, c.n_target, c.n_donors, c.ed_f, c.ed_g) * (TAU / math.sqrt(2.0))
    x = common.rng(cell.stream(r, "vhat")).chisquare(CHI_DF, len(c.row_ds))
    return donor_state_values(c, mu, b, u, eps, variance_estimate(c.row_v0, c.row_kv, x))


def _power_rows(family: str, effect: np.ndarray, band: np.ndarray, called: np.ndarray, c: Context) -> list[dict]:
    """The power records of one family: per effect size and donor-count band, the false null hypotheses and the
    calls among them."""
    out = []
    for value in np.unique(np.round(effect, 9)):
        at = np.abs(effect - value) < 1e-8
        for i, (name, _, _) in enumerate(c.bands):
            here = at & (band == i)
            if here.any():
                out.append({"method": METHOD, "scale": SCALE, "analysis": "", "status": DECIDED,
                            "unit": f"power {family} {labels.value_token(float(value))} {name}", "family": family,
                            "effect": float(value), "band": name, "n_alt": int(here.sum()),
                            "n_called": int(called[here].sum())})
    return out


def analyse(c: Context, zeta: np.ndarray, v: np.ndarray, truth: Truth, fits: stage2.ManyFits | None = None
            ) -> list[dict]:
    """The records of one replicate: stage 2 of every edge, the two-stage screen and the point-null family on
    scale O, and the false-call and power counts of each family against the truth (the truth flags: module
    docstring).  ``fits`` replaces the stage-2 fits (a test passes hand-made p-values)."""
    if fits is None:
        fits = stage2.fit_many(zeta, v, c.ds_state, c.ds_donor, c.edge_ptr)
    if len(fits.state) != c.n_edge_states:
        raise RuntimeError("the fits do not hold one entry per edge-state of the incidence")
    failed = fits.failed
    n_failed = int(failed.sum())
    index, ptr = fits.family()
    p_omnibus = fits.point_null_p()
    if n_failed:                                        # the tests of such an edge leave the families
        index = index[~failed[fits.edge[index]]]
        ptr = np.concatenate(([0], np.cumsum(np.bincount(fits.edge[index], minlength=c.n_edges))))
        p_omnibus = np.where(failed, np.nan, p_omnibus)
    scr = M.screen(fits.p_treat[index], ptr)
    null = M.interval_null(truth.delta[index])
    inside = np.diff(ptr) > 0
    null_edge = M.edge_null(M.interval_null(truth.delta), c.es_ptr)     # max_k |delta_ek| <= m, every eligible state
    in_point = ~np.isnan(p_omnibus)
    calls_point = M.point_null(p_omnibus)
    null_point = truth.shift == 0
    counted = {"meaningful": (M.false_calls(scr.calls, null), len(index), int(null.sum())),
               "stage1": (M.false_calls(scr.selected[inside], null_edge[inside]), int(inside.sum()),
                          int(null_edge[inside].sum())),
               "point_null": (M.false_calls(calls_point[in_point], null_point[in_point]), int(in_point.sum()),
                              int(null_point[in_point].sum()))}
    status = DECIDED if not n_failed else f"failed analysis: {n_failed} edges without a fit or a statistic"
    rows = [{"method": "dataset", "unit": "", "scale": "", "analysis": "", "status": DECIDED,
             "n_edges": c.n_edges, "n_edge_states": c.n_edge_states, "n_rows": c.n_rows,
             "n_testable": int(fits.testable.sum()), "n_omnibus_testable": int(fits.omnibus_testable.sum()),
             "n_selected": scr.n_selected, "level2": scr.level2, "tau2_mean": float(np.nanmean(fits.tau2)),
             "n_shift_sub": int(np.sum(np.abs(truth.shift - MU_SUB) < 1e-12)),
             "n_shift_large": int(np.sum(truth.shift > MU_SUB + 1e-12)), "n_failed_edges": n_failed}]
    for family, (count, n_family, n_null) in counted.items():
        rows.append({"method": METHOD, "scale": SCALE, "analysis": "", "unit": family, "status": status,
                     "decision": int(count.V > 0), "V": count.V, "D": count.D, "fdp": count.fdp,
                     "n_family": n_family, "n_null": n_null, "n_failed_edges": n_failed})
    alt = ~null
    rows += _power_rows("meaningful", np.abs(truth.delta[index][alt]), c.es_band[index][alt], scr.calls[alt], c)
    for family, edges, called in (("stage1", inside & ~null_edge, scr.selected),
                                  ("point_null", in_point & ~null_point, calls_point)):
        e = np.flatnonzero(edges)
        rows += _power_rows(family, truth.shift[e], c.es_band[truth.shift_es[e]], called[e], c)
    return rows


def replicate(cell, r: int, context: Context) -> list[dict]:
    """Replicate ``r`` of a truth cell of S4b: its truth, its unit values and variance estimates, and the record
    rows of its analysis (module docstring)."""
    if cell.scenario != SCENARIO:
        raise ValueError(f"not a cell of S4b: {cell.scenario} {cell.cell_id}")
    truth = draw_truth(cell, int(r), context)
    zeta, v = draw_values(cell, int(r), context, truth.mu)
    rows = analyse(context, zeta, v, truth)
    for row in rows:
        row["replicate"] = int(r)
    return rows


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------


def family_frame(cell, records: pd.DataFrame) -> pd.DataFrame:
    """Per replicate r < R and family of a cell: ``V_r``, ``D_r``, ``FDP_r`` and ``status``, the rows of the
    companion table.  A replicate whose analysis failed has FDP_r = 1 (``cond.fdr_claim_rule``); its V_r and D_r
    are the counts over the edges whose analysis did not fail."""
    rec = records[(records["method"] == METHOD) & records["unit"].isin(FAMILIES) & (records["replicate"] < cell.R)]
    failed = (rec["status"] != DECIDED).to_numpy()
    v, d = rec["V"].to_numpy(float), rec["D"].to_numpy(float)
    out = pd.DataFrame({"cell_id": cell.cell_id, "replicate": rec["replicate"].to_numpy(np.int64), "method": METHOD,
                        "family": rec["unit"].astype(str).to_numpy(), "V_r": v.astype(np.int64),
                        "D_r": d.astype(np.int64), "FDP_r": np.where(failed, 1.0, v / np.maximum(d, 1.0)),
                        "status": rec["status"].astype(str).to_numpy()}, columns=FDP_COLUMNS)
    return out.sort_values(["replicate", "method", "family"], kind="stable", ignore_index=True)


def _fwer(sub: pd.DataFrame) -> dict:
    """The counts of a family in a cell and its FWER, the share of replicates with a false call; a failed
    replicate counts as an event."""
    failed = (sub["status"] != DECIDED).to_numpy()
    n, n_failed = len(sub), int(failed.sum())
    n_events = int(((sub["V_r"].to_numpy() > 0) & ~failed).sum())
    rate = summary.rate_interval(n_events, n, n_failed, "event")
    return {"R": n, "n_decided": n, "n_untestable": 0, "n_failed": n_failed, "n_events": n_events,
            "failures": "event", "n": rate.n, "x": rate.x, "fwer": rate.rate, "fwer_lo": rate.lower,
            "fwer_hi": rate.upper}


def _pooled(x: np.ndarray, m: np.ndarray, label: str) -> dict:
    """A rate pooled over the tests of the replicates (x_r called among m_r) with its Korn-Graubard interval, the
    replicate as the cluster, and the replicate bootstrap next to it."""
    kg = intervals.korn_graubard(x, m)
    out = {"R": len(m), "n_decided": kg.clusters, "n_untestable": len(m) - kg.clusters, "n_failed": 0,
           "n_events": kg.events, "failures": "excluded", "n": kg.n_tests, "x": kg.events, "n_tests": kg.n_tests,
           "clusters": kg.clusters, "rate": math.nan if kg.rate is None else kg.rate,
           "lo": kg.lower if kg.has_interval else math.nan, "hi": kg.upper if kg.has_interval else math.nan,
           "interval": "Korn-Graubard", "label_kind": "", "label": "",
           "design_effect": math.nan if kg.design_effect is None else kg.design_effect}
    if kg.n_tests:
        out["boot_lo"], out["boot_hi"] = summary.bootstrap_interval(np.column_stack([x, m]), summary.ratio_of_sums,
                                                                    label)
    return out


def _power_counts(cell, records: pd.DataFrame) -> dict:
    """``{(family, effect, band): (x_r, m_r)}``, arrays over the replicates r < R of a cell; the band 'all' sums
    the donor-count bands."""
    rec = records[(records["method"] == METHOD) & records["unit"].astype(str).str.startswith("power ")
                  & (records["replicate"] < cell.R)]
    out: dict = {}
    if not len(rec):                                    # a cell without a false null hypothesis (T0)
        return out
    for (family, effect, band), g in rec.groupby(["family", "effect", "band"], sort=True, observed=True):
        for key in ((family, float(effect), band), (family, float(effect), "all")):
            x, m = out.setdefault(key, (np.zeros(cell.R, dtype=np.int64), np.zeros(cell.R, dtype=np.int64)))
            np.add.at(x, g["replicate"].to_numpy(), g["n_called"].to_numpy(np.int64))
            np.add.at(m, g["replicate"].to_numpy(), g["n_alt"].to_numpy(np.int64))
    return out


def _power_ident(family: str, effect: float, band: str) -> dict:
    what = "|delta|" if family == "meaningful" else "|mu|"
    where = "" if band == "all" else f", donors {band}"
    return {"method": f"{METHOD} {FAMILY_LABEL[family]}: power at {what} = {labels.value_token(effect)}{where}",
            "unit": family, "family": family, "metric": "power", "effect": effect, "band": band}


def summarise(cell, records: pd.DataFrame, context: Context) -> tuple[list[dict], pd.DataFrame, list[dict], dict]:
    """The rows of one complete cell: its rows of the summary table, its frame of the companion table, its count
    rows for ``cond.fdr_claim_rule`` and its per-replicate power counts."""
    row = cell.row(METHOD, SCALE)
    fam = family_frame(cell, records)
    data = records[(records["method"] == "dataset") & (records["replicate"] < cell.R)]
    n_sub, n_large = shifted_counts(cell.cell_id, context.n_edges)
    shared = {"scenario": SCENARIO, "cell_id": cell.cell_id, "scale": SCALE, "class": row.cls,
              "j_star": context.j_star, "n_edges": context.n_edges, "n_edge_states": context.n_edge_states,
              "n_rows": context.n_rows, "n_shift_sub": n_sub, "n_shift_large": n_large, "tau": TAU,
              "kappa_min": float(context.kappa_row.min()), "kappa_median": float(np.median(context.kappa_row)),
              "kappa_max": float(context.kappa_row.max())}
    if len(data):
        shared["testable_fraction"] = float(data["n_testable"].sum() / data["n_edge_states"].sum())
    rows, switch = [], []
    for family in FAMILIES:
        sub = fam[fam["family"] == family]
        rec = records[(records["method"] == METHOD) & (records["unit"] == family) & (records["replicate"] < cell.R)]
        ruled = family in RULE_FAMILIES
        new = shared | _fwer(sub) | {
            "unit": family, "family": family, "role": f"{D.FDR_CLAIM}:named" if ruled else "", "label_kind": "",
            "label": "", "V_mean": float(sub["V_r"].mean()), "D_mean": float(sub["D_r"].mean()),
            "n_family_mean": float(rec["n_family"].mean()), "n_null_mean": float(rec["n_null"].mean())}
        if all_null(cell.cell_id, family):              # the realised FDR is the FWER
            new |= {"metric": "FWER", "rate": new["fwer"], "lo": new["fwer_lo"], "hi": new["fwer_hi"],
                    "interval": "Clopper-Pearson"}
        else:                                           # the mean of FDP_r with the replicate bootstrap
            fdp = sub["FDP_r"].to_numpy(float)
            lo, hi = summary.bootstrap_interval(fdp, np.mean, cell.mcboot(family))
            new |= {"metric": "FDR", "rate": float(fdp.mean()), "lo": lo, "hi": hi,
                    "interval": "replicate bootstrap"}
        new["method"] = f"{METHOD} {FAMILY_LABEL[family]}: {new['metric']}"
        rows.append(new)
        if ruled:
            switch.append({"entry": ENTRY, "rule": D.FDR_CLAIM, "cell_id": cell.cell_id, "role": "named",
                           "method": METHOD, "candidate": family, "decision": "false call"}
                          | {k: new[k] for k in ("R", "n_decided", "n_untestable", "n_failed", "n_events")}
                          | {"replicates": f"0-{cell.R - 1}"})
    power = _power_counts(cell, records)
    for (family, effect, band), (x, m) in power.items():
        token = ("power", family, f"effect={labels.value_token(effect)}", f"band={band}")
        rows.append(shared | {"role": ""} | _power_ident(family, effect, band) | _pooled(x, m, cell.mcboot(*token)))
    return rows, fam, switch, power


def _frame(rows: list[dict], columns: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(rows, columns=columns)
    for c in INTEGERS:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").round().astype("Int64")
    return out


def tables(cells, root, context: Context) -> dict[str, pd.DataFrame]:
    """The tables of S4b from the stored records of its cells under ``root``.

    ``sim_cond_fdr``: per cell and family the FWER (Clopper-Pearson) or the realised FDR (the mean of FDP_r with
    its replicate-bootstrap interval) with the integer counts, and the power rows (pooled over the replicates,
    Korn-Graubard), also pooled over T2 and T3 when both are complete (cell id ``T2+T3``).
    ``sim_cond_s4b_fdp``: V_r, D_r and FDP_r per replicate and family of T1, T2 and T3, sorted by replicate and
    method.  ``switch_inputs``: the count rows of ``sim.switch_register`` entry 3 (false calls of the meaningful
    and point-null families per cell).  A cell whose replicates are not all stored is left out and named in
    ``context.skipped`` and in the ``skipped`` entry of every frame's ``attrs``.
    """
    cells = [c for c in cells if c.scenario == SCENARIO]
    counts = [(c, stored(c, root)) for c in cells]
    skipped = [(c.stem, n, c.R) for c, n in counts if n != c.R]
    rows, companion, switch, power = [], [], [], {}
    for cell in (c for c, n in counts if n == c.R):
        new, fam, sw, power[cell.cell_id] = summarise(cell, _store(root, cell).read(), context)
        rows += new
        switch += sw
        if cell.cell_id != "T0":
            companion.append(fam)
    pooled = [name for name in LARGE_PERCENT if name in power]
    if len(pooled) == len(LARGE_PERCENT):               # power pooled over T2 and T3, by effect size
        cid = "+".join(pooled)
        base = next(x for x in rows if x["cell_id"] == pooled[0])
        shared = {k: base[k] for k in ("scenario", "scale", "class", "j_star", "n_edges", "n_edge_states", "n_rows",
                                       "tau", "kappa_min", "kappa_median", "kappa_max")}
        size = {c.cell_id: c.R for c in cells}
        for family, effect, band in sorted({k for name in pooled for k in power[name] if k[2] == "all"}):
            x, m = (np.concatenate([power[name].get((family, effect, band),
                                                    (np.zeros(size[name], dtype=np.int64),) * 2)[i]
                                    for name in pooled]) for i in (0, 1))
            label = labels.sub(labels.cell_label("cond", SCENARIO, cid), "mcboot", "power", family,
                               f"effect={labels.value_token(effect)}")
            rows.append(shared | {"cell_id": cid, "role": ""} | _power_ident(family, effect, band)
                        | _pooled(x, m, label))
    fdp = pd.concat(companion, ignore_index=True) if companion else pd.DataFrame(columns=FDP_COLUMNS)
    fdp = fdp.sort_values(["replicate", "method", "cell_id", "family"], kind="stable", ignore_index=True)
    out = {TABLE: _frame(rows, COLUMNS), COMPANION: fdp, SWITCH: _frame(switch, SWITCH_COLUMNS)}
    context.skipped[:] = skipped
    for frame in out.values():
        frame.attrs["skipped"] = list(skipped)
    return out
