"""One replicate of a cell of the C4 simulation as record rows, and the calibration of the cells.

Keys followed (``PRESPECIFIED``):

* ``sim.assoc_methods``: the methods of a replicate.  Point methods in every replicate (N1, N2, N3, P or, in
  arm E, P-latent; P-split; P-RIN in arm E; MoM in arm A; P-partial-half and P-partial-full in arm B; in arm H
  N1 and P for the pairs (C, L) and (L, M)); in the cells with the bootstrap, B = 500 bootstrap replicates of
  every bootstrapped estimator of the cell and the comparator P-pig50 in arms A, F, G and H; on every replicate
  the pilot quantities and the status.
* ``sim.assoc_grid``, ``sim.streams``: the streams of a replicate.  The data come from the generator of the
  dataset label; split rr from ``<dataset>.split.r<rr>``; bootstrap replicate bbb from ``<dataset>.boot.b<bbb>``;
  the reweightings of N3 from ``<dataset>.N3``.  Every label is built by ``sagmb.sim.assoc.design``.
* ``sim.assoc_dgp``: sigma_X and sigma_Y of a cell (arms A to G, ``dgp.prepare``); lambda and sigma_M of a
  reliability level and sigma_L of a cell of arm H, and the Monte Carlo truths of its two pairs
  (``armh.calibrate``, ``armh.truths``).  :func:`calibrate` collects them; nothing of them is computed here.
* ``sim.assoc_metrics``: the truth of a row (rho_marg for the marginal methods, N1 to N3 among them; rho for the
  partial and the latent ones; the Monte Carlo truth of the pair in arm H) and the fields that its tables read.
* ``sim.run_rules`` (ii): one row per replicate, method and unit; the unit is the pair in arm H ('CL', 'LM') and
  empty elsewhere.
* ``assoc.splits``, ``assoc.estimator``, ``assoc.bootstrap``, ``assoc.partial``, ``assoc.gate``,
  ``assoc.decision``: through ``sagmb.assoc`` and ``sagmb.sim.assoc.methods``.

Use::

    calibration = calibrate(inputs)                      # once; write_calibration / read_calibration store it
    context = prepare(cell, inputs, calibration)         # once per cell and process
    rows = analyse(context, r)                           # the record rows of replicate r

One replicate (:func:`analyse`), in this order:

1. the data, from the generator of the dataset label (``dgp.draw``, or ``armh.draw`` in arm H);
2. its own 50 splits: the generator of split rr gives the donor order (``splits.draw_order``) and then, in arm B,
   the covariate noise of half 1 and of half 2; the split rule (``splits.split_batch``) and the weight matrix of
   the 100 halves (``splits.halves_matrix``); the half-scores of the 100 halves in one call and the full-data
   scores;
3. the point methods on these scores.  Each property is transformed once and serves every method that reads it:
   in arm E the rank-inverse-normal X serves P-latent (with 1{observed score > 0} for Y) and P-RIN (with the
   rank-inverse-normal observed score); in arm H the scores of L serve both pairs.  N1 to N3 read the full-data
   scores (in arm E the observed ones).  P-partial-half residualises every half-score on the six design
   covariates and the covariate of its half, P-partial-full on G^full = (G^(1) + G^(2)) / 2 of the split;
4. in a cell with the bootstrap, one run of ``bootstrap.run`` over the B generators, in blocks of 100.  The
   engine takes from generator b the donor draw, the two donor orders, the TF and the target weights; in arm B
   the score function then takes from the same generator the covariate noise of the replicate's four halves
   (split 1 half 1, split 1 half 2, split 2 half 1, split 2 half 2).  Every bootstrapped estimator of the cell is
   a variant of this one run: in arm B P and P-partial-half (the half-scores of the replicate residualised with
   its edge weights), in arm H the two pairs.  P-pig50 applies the TF and target weights of the same run to the
   transformed half-scores of step 3.

Status of a row.  'ok', or the reason why the method has no usable result: the reasons of
``sagmb.sim.assoc.methods`` ('no finite rhohat', 'failed tetrachoric or biserial fit'); 'failed split' on every
row of a replicate in which a half of one of its 50 splits has no donor with cells; ``'failed: <ErrorName>'``
when a method, or a step it rests on, raised a numerical error on its data (``ArithmeticError``,
``numpy.linalg.LinAlgError``), with the message in ``note``.  A failure never stops the replicate; any other
exception is an error of the code and passes.  A bootstrap half without a donor is not a failure: its scores are
missing and the estimator leaves the split out of the bootstrap replicate.

A row is a plain dict with the keys :data:`COLUMNS`: ``replicate``, ``method``, ``unit``, every field of
``methods.ALL_FIELDS`` (those that the method does not compute hold ``methods.missing``: NaN for a float, None
for a flag or a count), and :data:`EXTRA_FIELDS`.  Two calls of :func:`analyse` give the same rows, in any order
of the replicates.
"""
from __future__ import annotations

import dataclasses
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from sagmb import common
from sagmb.assoc import bootstrap
from sagmb.assoc import gate
from sagmb.assoc import partial as pa
from sagmb.assoc import splits as sp
from sagmb.sim import labels
from sagmb.sim.assoc import armh, dgp
from sagmb.sim.assoc import design as grid
from sagmb.sim.assoc import methods as mt
from sagmb.sim.assoc.inputs import Inputs, Structure

PARAMS_DIR = "params"                              # folder of the calibration under the root of the simulation
CALIBRATION_JSON = "calibration.json"
CALIBRATION_CSV = "calibration.csv"
CALIBRATION_COLUMNS = ("arm", "unit", "quantity", "value", "target", "achieved", "steps", "flag", "lo", "hi",
                       "mc_se", "n", "stream")
REACHED = "ok"                                     # flag: the achieved value is within the tolerance of the target
NOT_REACHED = "not reached"
TRUTH_QUANTITY = "truth_"                          # + the pair: the quantity of an arm-H truth

FAILED = "failed: "                                # status of a method that raised: FAILED + the error name
RHO_METHODS = ("P-latent", "P-partial-half", "P-partial-full")     # compared with rho; the others with rho_marg
PARTIAL_VARIANT = "P-partial-half"
EXTRA_FLOATS = ("rel_star_x_all", "rel_star_y_all")                # mean rel* over all B bootstrap replicates
EXTRA_FIELDS = EXTRA_FLOATS + ("note",)
KEY = ("replicate", "method", "unit")
COLUMNS = KEY + mt.ALL_FIELDS + EXTRA_FIELDS
TEXT_COLUMNS = ("method", "unit", "status", "note")
FLOAT_COLUMNS = tuple(f for f in mt.ALL_FIELDS if f in mt.FLOAT_FIELDS) + EXTRA_FLOATS
COUNT_COLUMNS = tuple(f for f in mt.ALL_FIELDS if f in mt.COUNT_FIELDS)
FLAG_COLUMNS = tuple(f for f in mt.ALL_FIELDS if f in mt.FLAG_FIELDS)
STAGES = ("data", "splits", "scores", "point", "bootstrap", "pig50")          # the keys of ``timings``
_NUMERICAL = (ArithmeticError, np.linalg.LinAlgError)


# ----------------------------------------------------------------------------
# Calibration
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Sigma:
    """The error scales of a cell of arms A to G: ``sigma_x`` and ``sigma_y`` as ``dgp.prepare`` gives them for
    the targets ``rel_x`` and ``rel_y``, with the expected split-half reliability that each achieves on the 50
    application splits (``dgp.expected_reliability``)."""

    cell_id: str
    arm: str
    rel_x: float
    rel_y: float
    sigma_x: float
    sigma_y: float
    achieved_x: float
    achieved_y: float


@dataclass(frozen=True)
class Calibration:
    """The calibrated values of the simulation on one set of inputs.

    ``source``: ``Inputs.source``; ``J_main``: the J of the main structure; ``n_splits``: the application splits
    that the calibration used.  ``sigma``: one :class:`Sigma` per cell of arms A to G.  ``arm_h``: the
    ``armh.Calibration`` (lambda and sigma_M per level, sigma_L per cell) and ``truths``: the ``armh.Truths`` of
    the two pairs at each rho; both None when arm H was left out."""

    source: str
    J_main: int
    n_splits: int
    sigma: tuple[Sigma, ...]
    arm_h: armh.Calibration | None = None
    truths: armh.Truths | None = None

    def of(self, cell_id: str) -> Sigma:
        """The scales of a cell of arms A to G."""
        for s in self.sigma:
            if s.cell_id == cell_id:
                return s
        raise KeyError(f"the calibration has no cell {cell_id!r}")

    def table(self) -> pd.DataFrame:
        """The calibration as a long table with the columns :data:`CALIBRATION_COLUMNS` (:func:`calibration_table`)."""
        return calibration_table(self)

    def to_dict(self) -> dict:
        """The calibration as a dict of plain values (the content of the JSON file)."""
        return {"source": self.source, "J_main": self.J_main, "n_splits": self.n_splits,
                "sigma_tolerance": dgp.TOL_REL, "sigma": [dataclasses.asdict(s) for s in self.sigma],
                "arm_h": None if self.arm_h is None else {"tolerance": self.arm_h.tol, "values": self.arm_h.rows()},
                "truths": None if self.truths is None else self.truths.rows()}

    @classmethod
    def from_dict(cls, d: Mapping) -> "Calibration":
        """The calibration from :meth:`to_dict`."""
        h = d.get("arm_h")
        t = d.get("truths")
        return cls(source=str(d["source"]), J_main=int(d["J_main"]), n_splits=int(d["n_splits"]),
                   sigma=tuple(Sigma(str(s["cell_id"]), str(s["arm"]), *(float(s[f]) for f in _SIGMA_FLOATS))
                               for s in d["sigma"]),
                   arm_h=None if h is None else armh.Calibration.from_rows(h["values"], float(h["tolerance"])),
                   truths=None if t is None else armh.Truths.from_rows(t))


_SIGMA_FLOATS = ("rel_x", "rel_y", "sigma_x", "sigma_y", "achieved_x", "achieved_y")


def cells_of(inputs: Inputs, arm: str | None = None) -> tuple[grid.Cell, ...]:
    """The cells of the grid on these inputs (arm G on every other structure that the inputs hold), in the order
    of ``design.cells``."""
    return tuple(c for c in grid.cells(dict(inputs.e4_sizes), inputs.J_main, arm) if c.structure in inputs.structures)


def calibrate(inputs: Inputs, *, arms: Sequence[str] | None = None,
              h_level_reps: int = grid.H_CALIB_LEVEL_REPS, h_cell_reps: int = grid.H_CALIB_CELL_REPS,
              h_truth_draws: int = grid.H_TRUTH_DRAWS,
              rng_for: Callable[[str], np.random.Generator] = common.rng) -> Calibration:
    """The calibrated values of every cell (``sim.assoc_dgp``).

    Arms A to G: sigma_X and sigma_Y of each cell from ``dgp.prepare`` (the bisection on the 50 application
    splits of ``inputs``), with the expected reliability achieved.  Arm H: ``armh.calibrate`` on the main
    structure (lambda and sigma_M per level on the stream ``sim.assoc.H.calib.rel=<rel>``, sigma_L per cell on
    ``sim.assoc.H.calib.rho=<rho>,rel=<rel>``) and ``armh.truths`` on the stream ``sim.assoc.H.truth``.  The
    result depends on nothing but the inputs and these streams.

    ``arms``: the arms to calibrate (default: all; without 'H' the arm-H values are None).  ``h_level_reps``,
    ``h_cell_reps``, ``h_truth_draws``: the calibration replicates per level and per cell and the draws of the
    truths (200, 100 and 100; fewer only in tests and trial runs).  ``rng_for``: the generator of a label.
    """
    wanted = set(grid.ARMS if arms is None else arms)
    if not wanted <= set(grid.ARMS):
        raise ValueError(f"not arms: {sorted(wanted - set(grid.ARMS))}")
    sigma = []
    for c in cells_of(inputs):
        if c.arm == "H" or c.arm not in wanted:
            continue
        p = dgp.prepare(c, inputs)
        sigma.append(Sigma(c.cell_id, c.arm, p.rel_x, p.rel_y, p.sigma_x, p.sigma_y,
                           dgp.expected_reliability(p.sigma_x, inputs.split_W, p.V_x),
                           dgp.expected_reliability(p.sigma_y, inputs.split_W, p.V_y)))
    arm_h = truths = None
    if "H" in wanted:
        arm_h = armh.calibrate(inputs, rng_for, n_level=int(h_level_reps), n_cell=int(h_cell_reps))
        truths = armh.truths(inputs.main, rng_for(grid.H_TRUTH), n_draws=int(h_truth_draws))
    return Calibration(source=inputs.source, J_main=int(inputs.J_main), n_splits=int(inputs.n_splits),
                       sigma=tuple(sigma), arm_h=arm_h, truths=truths)


def _h_unit(rel: float | None = None, rho: float | None = None) -> str:
    """The unit of an arm-H value: the cell id for (rho, rel), ``arm=H,rel=<rel>`` for a level and
    ``arm=H,rho=<rho>`` for a truth, the values typed as the cell ids type them."""
    factors: list[tuple[str, object]] = [("arm", "H")]
    if rho is not None:
        factors.append(("rho", 0 if float(rho) == 0 else float(rho)))
    if rel is not None:
        factors.append(("rel", float(rel)))
    return labels.cell_id(factors)


def _flag(achieved: float, target: float, tol: float) -> str:
    return REACHED if abs(achieved - target) <= tol else NOT_REACHED


def calibration_table(calibration: Calibration) -> pd.DataFrame:
    """The calibration as a long table, one row per calibrated value or truth, columns
    :data:`CALIBRATION_COLUMNS`:

    * ``arm``; ``unit``: the cell id (sigma_x and sigma_y of a cell of arms A to G, sigma_L of an arm-H cell),
      the level ``arm=H,rel=<rel>`` (lambda, sigma_M) or ``arm=H,rho=<rho>`` (the truths, which do not depend on
      the reliability);
    * ``quantity``: 'sigma_x', 'sigma_y', 'lambda', 'sigma_M', 'sigma_L', 'truth_CL' or 'truth_LM'; ``value``;
    * ``target``: the reliability aimed at; ``achieved``: the reliability at the value (arms A to G: the expected
      split-half reliability on the application splits; arm H: the mean over the calibration replicates);
      ``flag``: 'ok' when the two agree within the tolerance of the search, 'not reached' otherwise; the three
      are empty for a truth;
    * ``steps``: evaluations of the mean reliability in the search, ``lo``, ``hi``: its last bracket (arm H only);
    * ``mc_se``: the Monte Carlo standard error of a truth; ``n``: the application splits (arms A to G), the
      calibration replicates (arm H) or the draws of a truth; ``stream``: the label of the stream (arm H).
    """
    rows = []
    for s in calibration.sigma:
        for q, value, target, achieved in (("sigma_x", s.sigma_x, s.rel_x, s.achieved_x),
                                           ("sigma_y", s.sigma_y, s.rel_y, s.achieved_y)):
            rows.append({"arm": s.arm, "unit": s.cell_id, "quantity": q, "value": value, "target": target,
                         "achieved": achieved, "flag": _flag(achieved, target, dgp.TOL_REL),
                         "n": calibration.n_splits})
    if calibration.arm_h is not None:
        for c in calibration.arm_h.values:
            rows.append({"arm": "H", "unit": _h_unit(c.rel, c.rho), "quantity": c.parameter, "value": c.value,
                         "target": c.rel, "achieved": c.achieved, "steps": int(c.steps),
                         "flag": REACHED if c.reached else NOT_REACHED, "lo": c.lo, "hi": c.hi,
                         "n": int(c.n_replicates), "stream": c.label})
    if calibration.truths is not None:
        for t in calibration.truths.values:
            rows.append({"arm": "H", "unit": _h_unit(rho=t.rho), "quantity": TRUTH_QUANTITY + t.pair,
                         "value": t.value, "mc_se": t.mc_se, "n": int(t.n_draws), "stream": grid.H_TRUTH})
    out = pd.DataFrame(rows, columns=list(CALIBRATION_COLUMNS))
    for c in ("flag", "stream"):
        out[c] = out[c].fillna("")
    for c in ("steps", "n"):
        out[c] = out[c].astype("Int64")
    return out


def calibration_paths(root) -> tuple[Path, Path]:
    """``(<root>/params/calibration.json, <root>/params/calibration.csv)``."""
    folder = Path(root) / PARAMS_DIR
    return folder / CALIBRATION_JSON, folder / CALIBRATION_CSV


def write_calibration(calibration: Calibration, root) -> tuple[Path, Path]:
    """Write the calibration under ``<root>/params/``: the JSON file that :func:`read_calibration` reads (every
    number in shortest round-trip form) and the long table of :func:`calibration_table` as CSV.  Returns the two
    paths."""
    path_json, path_csv = calibration_paths(root)
    path_json.parent.mkdir(parents=True, exist_ok=True)
    path_json.write_text(json.dumps(calibration.to_dict(), indent=1) + "\n", encoding="utf-8")
    calibration_table(calibration).to_csv(path_csv, index=False, lineterminator="\n")
    return path_json, path_csv


def read_calibration(root) -> Calibration:
    """The calibration stored under ``<root>/params/`` by :func:`write_calibration`."""
    path_json, _ = calibration_paths(root)
    return Calibration.from_dict(json.loads(path_json.read_text(encoding="utf-8")))


# ----------------------------------------------------------------------------
# The context of a cell
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Context:
    """What the replicates of a cell share (:func:`prepare`).

    ``cell``; ``inputs``; ``structure``: the structure the cell runs on.  ``params``: ``dgp.Params`` with the
    calibrated sigma, or ``armh.Params`` (rho, lambda, sigma_L, sigma_M) in arm H.  ``rows``: the (method, unit)
    rows of a replicate in their order (``design.rows``).  ``truths``: (method, unit) -> the truth of the row.
    ``pairs``: unit -> the names of its two properties in the score dicts (('X', 'Y'); in arm H ('C', 'L') and
    ('L', 'M')).  ``variants``: (method, unit) -> the name of its variant in the bootstrap run, for the rows with
    the bootstrap; ``kinds``: variant -> the kinds of its two properties.  ``nodes``: the TF and target indicator
    matrices of the pilot quantities.  ``fixed``: the spline basis of the six design covariates (arm B).
    ``layout``: the compact eligibility of the structure (arm H).  ``B``: bootstrap replicates; ``block_size``:
    those evaluated together."""

    cell: grid.Cell
    inputs: Inputs
    structure: Structure
    params: object
    rows: tuple[tuple[str, str], ...]
    truths: Mapping[tuple[str, str], float]
    pairs: Mapping[str, tuple[str, str]]
    variants: Mapping[tuple[str, str], str]
    kinds: Mapping[str, tuple[str, str]]
    nodes: gate.Nodes
    fixed: pa.FixedBasis | None = None
    layout: armh.Layout | None = None
    B: int = grid.B_BOOT
    block_size: int = bootstrap.BLOCK_SIZE

    def label(self, r: int, timing: bool = False) -> str:
        """The dataset label of replicate ``r``, or of the timing-only dataset ``r`` (never a replicate stream)."""
        return grid.timing_label(self.cell, r) if timing else grid.dataset_label(self.cell, r)


def method_truths(cell: grid.Cell, params, calibration: Calibration) -> dict[tuple[str, str], float]:
    """(method, unit) -> the truth that the row is compared with (``sim.assoc_metrics``): in arm H the Monte
    Carlo truth of the pair at the cell's rho; elsewhere rho for the partial and the latent methods
    (:data:`RHO_METHODS`) and rho_marg for every other method, N1 to N3 among them.  The two differ in arm B
    only."""
    if cell.arm == "H":
        if calibration.truths is None:
            raise ValueError("the calibration holds no arm-H truths")
        return {(m, pair): float(calibration.truths.value(cell.rho, pair)) for m, pair in grid.rows(cell)}
    return {(m, pair): float(params.truth_partial if m in RHO_METHODS else params.truth)
            for m, pair in grid.rows(cell)}


def prepare(cell, inputs: Inputs, calibration: Calibration, *, B: int = grid.B_BOOT,
            block_size: int = bootstrap.BLOCK_SIZE) -> Context:
    """The context of a cell: everything that does not depend on the replicate.

    ``cell``: a ``design.Cell`` or a cell id of the grid on ``inputs``; ``calibration``: :func:`calibrate` or
    :func:`read_calibration` (the sigma of the cell, or the arm-H values and truths, are taken from it).  ``B``:
    bootstrap replicates of a cell with the bootstrap (500; fewer only in tests and trial runs: replicate b then
    still draws from ``<dataset>.boot.b<bbb>``); ``block_size``: bootstrap replicates evaluated together (the
    rows do not depend on it).
    """
    if isinstance(cell, str):
        found = [c for c in cells_of(inputs) if c.cell_id == cell]
        if not found:
            raise KeyError(f"no cell {cell!r} on these inputs")
        cell = found[0]
    if not 1 <= int(B) <= grid.B_BOOT or int(block_size) < 1:
        raise ValueError(f"B is 1 to {grid.B_BOOT} and the block size at least 1")
    st = inputs.structures[cell.structure]
    fixed = layout = None
    if cell.arm == "H":
        if calibration.arm_h is None:
            raise ValueError("the calibration holds no arm-H values")
        params = calibration.arm_h.params(cell.rho, cell.rel_x)
        layout = armh.layout(st)
        pairs = {"CL": ("C", "L"), "LM": ("L", "M")}
    else:
        s = calibration.of(cell.cell_id)
        params = dataclasses.replace(dgp.prepare(cell, inputs), sigma_x=s.sigma_x, sigma_y=s.sigma_y)
        pairs = {"": ("X", "Y")}
        if cell.arm == "B":
            fixed = pa.fixed_basis(st.cov)
            _ = fixed.pairs                               # built once here, used by every weighted fit
    if tuple(pairs) != tuple(cell.pairs):
        raise ValueError(f"cell {cell.cell_id}: the pairs {cell.pairs} are not those of its arm")
    variants = {(m, pair): (pair if cell.arm == "H" else m) for m, pair in grid.boot_rows(cell)}
    y_kind = bootstrap.BINARY if cell.arm == "E" else bootstrap.CONTINUOUS
    kinds = {v: (bootstrap.CONTINUOUS, y_kind) for v in variants.values()}
    return Context(cell=cell, inputs=inputs, structure=st, params=params, rows=grid.rows(cell),
                   truths=method_truths(cell, params, calibration), pairs=pairs, variants=variants, kinds=kinds,
                   nodes=gate.nodes(st.tf, st.tg, st.n_T, st.n_G), fixed=fixed, layout=layout, B=int(B),
                   block_size=int(block_size))


# ----------------------------------------------------------------------------
# Scores of a set of halves
# ----------------------------------------------------------------------------


def empty_halves(V, w) -> np.ndarray:
    """bool (H,): the halves of the weight matrix ``V`` (D, H) without a donor with cells (weight sum 0)."""
    return ~((np.asarray(V, dtype=np.float64).T @ np.asarray(w, dtype=np.float64)) > 0)


def half_scores(context: Context, data, V, generators: Sequence[np.random.Generator] = (),
                per: int = 2) -> dict[str, np.ndarray]:
    """The scores of the halves ``V`` (D, H) of one replicate, by property name, each float64 (n, H): 'X' and 'Y'
    (in arm E 'Y' is the observed score; in arm B also the covariate 'G'), or 'C', 'L' and 'M' in arm H.

    Arm B: the covariate noise is drawn here, from each of ``generators`` in turn the noise of its ``per``
    halves (``dgp.covariate_noise``: 2 halves of a split, 4 halves of a bootstrap replicate), so the generators
    must stand where the donor order, or the five draws of a bootstrap replicate, left them.  A half without a
    donor with cells has scores NaN (the covariate stays finite)."""
    st = context.structure
    if context.cell.arm == "H":
        s = armh.half_scores(data, V)
        return {"C": s.C, "L": s.L, "M": s.M}
    empty = empty_halves(V, st.w)
    if empty.any():                                    # a placeholder half; its scores are set to NaN below
        V = np.array(V, dtype=np.float64)
        V[:, empty] = 1.0
    noise = dgp.covariate_noise(generators, st.n, per) if context.cell.arm == "B" else None
    s = dgp.half_scores(data, V, noise)
    if empty.any():
        s.X[:, empty] = np.nan
        s.Y[:, empty] = np.nan
    out = {"X": s.X, "Y": s.Y}
    if s.G is not None:
        out["G"] = s.G
    return out


def full_scores(context: Context, data) -> dict[str, np.ndarray]:
    """The full-data scores of one replicate by property name, each (n,) (in arm E 'Y' is the observed score)."""
    if context.cell.arm == "H":
        s = armh.full_scores(data)
        return {"C": s.C, "L": s.L, "M": s.M}
    s = dgp.full_scores(data)
    return {"X": s.X, "Y": s.Y}


# ----------------------------------------------------------------------------
# Rows of a replicate
# ----------------------------------------------------------------------------


class _Rows:
    """The rows of one replicate while they are filled: the values of each planned (method, unit) and the rows
    that a failure marked."""

    def __init__(self, context: Context, r: int):
        self.context = context
        self.r = int(r)
        self.values: dict[tuple[str, str], dict] = {key: {} for key in context.rows}
        self.failed: dict[tuple[str, str], tuple[str, str]] = {}

    def has(self, method: str, unit: str = "") -> bool:
        return (method, unit) in self.values

    def put(self, key: tuple[str, str], values: Mapping) -> None:
        """Add values to the row ``key`` (ignored for a row that the cell does not have)."""
        if key in self.values:
            self.values[key].update(values)

    def fail(self, keys, status: str, note: str) -> None:
        """Mark rows as failed; the first failure of a row is kept."""
        for key in keys:
            if key in self.values and key not in self.failed:
                self.failed[key] = (status, note)

    def attempt(self, keys, fn: Callable[[], object]):
        """``fn()``; a numerical error marks the rows ``keys`` as failed and gives None.  Any other exception
        passes."""
        try:
            return fn()
        except _NUMERICAL as err:
            self.fail(keys, FAILED + type(err).__name__, f"{type(err).__name__}: {err}")
            return None

    def rows(self) -> list[dict]:
        out = []
        for key, values in self.values.items():
            method, unit = key
            values = dict(values, truth=self.context.truths[key])
            note = ""
            if key in self.failed:
                values["status"], note = self.failed[key]
            elif "status" not in values:
                raise RuntimeError(f"no result for the row {key} of cell {self.context.cell.cell_id}")
            own = mt.row(method, {f: v for f, v in values.items() if f in mt.FIELDS[method]})
            row = {"replicate": self.r, "method": method, "unit": unit}
            row.update((f, own[f] if f in own else mt.missing(f)) for f in mt.ALL_FIELDS)
            row.update((f, float(values.get(f, math.nan))) for f in EXTRA_FLOATS)
            row["note"] = note
            out.append(row)
        return out


def typed(records) -> pd.DataFrame:
    """A table of record rows with one type per column, whatever the rows hold: ``records`` is a list of the
    rows of :func:`analyse` or a table read from a store (where a count or a flag is an integer column when every
    row of the part has it, a float column with NaN when some lack it, and empty when all do).

    ``replicate`` int64; :data:`TEXT_COLUMNS` str; :data:`FLOAT_COLUMNS` float64 (NaN = no value);
    :data:`COUNT_COLUMNS` the nullable integer type ``Int64`` and :data:`FLAG_COLUMNS` the nullable ``Int8``
    (``<NA>`` = no value).  Other columns (the core columns of the store that the rows do not fill) stay as they
    are."""
    df = records.copy() if isinstance(records, pd.DataFrame) else pd.DataFrame.from_records(list(records))
    for c in df.columns:
        if c == "replicate":
            df[c] = df[c].astype(np.int64)
        elif c in TEXT_COLUMNS:
            df[c] = df[c].astype(object).where(df[c].notna(), "").astype(str)
        elif c in FLOAT_COLUMNS:
            df[c] = pd.to_numeric(df[c], errors="raise").astype(np.float64)
        elif c in COUNT_COLUMNS or c in FLAG_COLUMNS:
            df[c] = pd.to_numeric(df[c], errors="raise").astype("Int64" if c in COUNT_COLUMNS else "Int8")
    return df


def _laps(timings: dict | None) -> Callable[[str], None]:
    clock = [time.perf_counter()]

    def lap(stage: str) -> None:
        now = time.perf_counter()
        if timings is not None:
            timings[stage] = timings.get(stage, 0.0) + now - clock[0]
        clock[0] = now

    return lap


def _columns(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Half 1 and half 2 of every split from the scores of its halves (n, 2 R): the even and the odd columns."""
    return a[:, 0::2], a[:, 1::2]


def _point_methods(context: Context, out: _Rows, dataset: str, half: Mapping[str, np.ndarray],
                   full: Mapping[str, np.ndarray]) -> dict[str, mt.Point | None]:
    """The point methods of a replicate from the half-scores of its 50 splits and its full-data scores; returns
    the point part of the cell's estimator per unit (None where it failed)."""
    cell, st, nd, truths = context.cell, context.structure, context.nodes, context.truths
    estimator = cell.estimator
    binary_y = cell.arm == "E"
    done: dict[tuple[str, bool], tuple[np.ndarray, np.ndarray]] = {}

    def transformed(name: str, binary: bool = False) -> tuple[np.ndarray, np.ndarray]:
        if (name, binary) not in done:
            done[(name, binary)] = mt.transform(*_columns(half[name]), binary)
        return done[(name, binary)]

    points: dict[str, mt.Point | None] = {}
    for unit, (xn, yn) in context.pairs.items():
        key = (estimator, unit)
        pt = out.attempt([key, ("P-split", unit), ("P-pig50", unit)],
                         lambda: mt.point_from_scores(*transformed(xn), *transformed(yn, binary_y), nd, truths[key],
                                                      binary_y=binary_y))
        points[unit] = pt
        if pt is not None:
            out.put(key, pt.row)
            out.put(("P-split", unit), pt.psplit)
        if out.has("P-RIN", unit):
            rin = out.attempt([("P-RIN", unit)],
                              lambda: mt.point_from_scores(*transformed(xn), *transformed(yn), nd,
                                                           truths[("P-RIN", unit)]))
            if rin is not None:
                out.put(("P-RIN", unit), rin.row)
        fx, fy = full[xn], full[yn]
        naive = out.attempt([("N1", unit), ("N2", unit)], lambda: mt.n1_n2(fx, fy, truths[("N1", unit)]))
        if naive is not None:
            out.put(("N1", unit), naive[0])
            out.put(("N2", unit), naive[1])
        if out.has("N3", unit):
            n3 = out.attempt([("N3", unit)],
                             lambda: mt.n3(fx, fy, st.tf, st.tg, st.n_T, st.n_G, common.rng(grid.n3_label(dataset)),
                                           truths[("N3", unit)]))
            if n3 is not None:
                out.put(("N3", unit), n3)
        if out.has("MoM", unit):
            mom = out.attempt([("MoM", unit)], lambda: mt.mom(fx, fy, *_columns(half[xn]), *_columns(half[yn]),
                                                              truths[("MoM", unit)]))
            if mom is not None:
                out.put(("MoM", unit), mom)
    if cell.arm == "B":
        x1, x2 = _columns(half["X"])
        y1, y2 = _columns(half["Y"])
        g1, g2 = _columns(half["G"])
        g_full = mt.full_covariate(g1, g2)
        for method, (c1, c2) in (("P-partial-half", (g1, g2)), ("P-partial-full", (g_full, g_full))):
            res = out.attempt([(method, "")],
                              lambda: mt.partial_point(x1, x2, y1, y2, context.fixed, c1, c2, nd, truths[(method, "")],
                                                       unres=points[""]))
            if res is not None:
                out.put((method, ""), res.row)
    return points


def _bootstrap(context: Context, out: _Rows, dataset: str, data, points: Mapping[str, mt.Point | None],
               lap: Callable[[str], None], timings: dict | None, detail: dict | None) -> None:
    """The bootstrap of a replicate: one run for every bootstrapped estimator of the cell, then P-pig50 from the
    TF and target weights of the same run."""
    cell, st = context.cell, context.structure
    pig = [key for key in context.rows if key[0] == "P-pig50"]
    scores_of = {variant: context.pairs[unit] for (_, unit), variant in context.variants.items()
                 if variant != PARTIAL_VARIANT}
    generators = [common.rng(grid.boot_label(dataset, b)) for b in range(context.B)]
    stages: dict[str, float] = {}

    def scores(block: bootstrap.Block) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        s = half_scores(context, data, block.V, block.generators, bootstrap.N_COLUMNS)
        scored = {variant: (s[xn], s[yn]) for variant, (xn, yn) in scores_of.items()}
        if cell.arm == "B":
            rx, ry = pa.residualise_block([s["X"], s["Y"]], context.fixed, s["G"], block.weights)
            scored[PARTIAL_VARIANT] = (rx, ry)
        return scored

    res = out.attempt(list(context.variants) + pig,
                      lambda: bootstrap.run(generators, scores, dict(context.kinds), tf=st.tf, tg=st.tg,
                                            counts=st.N_state, n_tf=st.n_T, n_tg=st.n_G,
                                            block_size=context.block_size, timings=stages))
    if timings is not None:
        for stage, seconds in stages.items():
            timings[f"bootstrap.{stage}"] = timings.get(f"bootstrap.{stage}", 0.0) + seconds
    lap("bootstrap")
    if res is None:
        return
    if detail is not None:
        detail["boot"] = res
    for key, variant in context.variants.items():
        block = res.pairs[variant]
        out.put(key, mt.boot(block, context.truths[key]).row)
        all_x, all_y = bootstrap.mean_relstar(block)
        out.put(key, {"rel_star_x_all": all_x, "rel_star_y_all": all_y})
    if pig:
        weights = mt.edge_weights(res.w_tf, res.w_tg, st.tf, st.tg)
        for key in pig:
            pt = points.get(key[1])
            if pt is None:                               # the point part failed: the row is marked already
                continue
            row = out.attempt([key], lambda: mt.pig50_row(pt, weights, context.truths[key]))
            if row is not None:
                out.put(key, row)
        lap("pig50")


def analyse(context: Context, r: int, *, timing: bool = False, timings: dict | None = None,
            detail: dict | None = None) -> list[dict]:
    """The record rows of replicate ``r`` of the context's cell: one dict per (method, unit) of ``context.rows``
    in their order, with the keys :data:`COLUMNS` (module docstring).

    ``timing``: analyse the timing-only dataset ``r`` (stream ``sim.assoc.<cell id>.timing<r>``) in place of the
    replicate.  ``timings``: a dict to which the wall seconds of each of :data:`STAGES` are added (and those of
    the stages of the bootstrap run under ``bootstrap.<stage>``).  ``detail``: a dict that receives the objects
    of the replicate: 'dataset' (its label), 'data', 'V' (the weight matrix of the 100 halves), 'half' and 'full'
    (the raw scores by property name), 'points' (the point part of the estimator per unit) and 'boot' (the
    ``bootstrap.BootResult``).  Neither changes the rows.
    """
    st = context.structure
    dataset = context.label(r, timing)
    out = _Rows(context, r)
    lap = _laps(timings)
    data = (armh.draw if context.cell.arm == "H" else dgp.draw)(context.params, st, common.rng(dataset))
    lap("data")
    generators = [common.rng(label) for label in grid.split_labels(dataset)]
    orders = np.stack([sp.draw_order(g, st.D) for g in generators])
    V = sp.halves_matrix(sp.split_batch(orders, st.N_state))
    lap("splits")
    if detail is not None:
        detail.update(dataset=dataset, data=data, V=V)
    if empty_halves(V, st.w).any():
        out.fail(context.rows, mt.FAILED_SPLIT, "a half of a split has no donor with cells")
        return out.rows()
    half = half_scores(context, data, V, generators, 2)
    full = full_scores(context, data)
    lap("scores")
    points = _point_methods(context, out, dataset, half, full)
    lap("point")
    if detail is not None:
        detail.update(half=half, full=full, points=points)
    if context.cell.boot:
        _bootstrap(context, out, dataset, data, points, lap, timings, detail)
    return out.rows()
