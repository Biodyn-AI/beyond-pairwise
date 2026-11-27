"""Design of the C4 (association) simulation: arms, cells, methods, rule units, stream labels, cost projection.

Plain data built from the frozen key texts; the module reads no file and draws nothing.

Keys followed:

* ``sim.assoc_grid``: the cells of arms A to H with their ids, R, bootstrap flag and replicate class
  (:class:`Cell`, :func:`cells`, :func:`cell`), the streams of a replicate (:func:`dataset_label`,
  :func:`split_label`, :func:`boot_label`, :func:`timing_label`) and the cost projection
  (:func:`cost_breakdown`, :func:`projected_cpu_hours`);
* ``sim.assoc_structure``: the main structure (:func:`main_structure`) and the arm-G structures, E4 at every other
  J candidate with |E4(J)| >= 200 (:func:`arm_g_structures`), which is why the grid takes the sizes |E4(J)|;
* ``sim.assoc_methods``: the methods of a cell, those with the bootstrap and the record rows (:func:`methods`,
  :func:`boot_methods`, :func:`rows`, :func:`boot_rows`);
* ``sim.assoc_dgp``: the constants a cell hands to its generator (variance shares, delta, psi, omega, pi) and the
  arm-H calibration and truth streams (:func:`h_calib_label`, :data:`H_TRUTH`);
* ``sim.streams``: every label is written by ``sagmb.sim.labels``; the replicate index has 4 digits, a split index
  2 and a bootstrap index 3; the resampling streams :func:`mcboot_label`, :func:`kappa_mcboot_label` and
  :data:`FLOOR_OC_MCBOOT`;
* ``sim.replicate_policy``: class D for a cell that a switching rule reads, class P otherwise;
* ``assoc.reliability_floor_rule``, ``assoc.m_latent_rule``, ``assoc.kappa_se_rule`` and ``assoc.partial_rule`` with
  entries 10 to 13 of ``sim.switch_register``: the units of each rule and the pools of its criteria as data
  (:class:`Unit`, :class:`Pool`, :func:`floor_units`, :func:`floor_pools`, :func:`m_latent_units`,
  :func:`m_latent_pools`, :func:`kappa_cells`, :func:`kappa_latent_cells`, :func:`partial_units`,
  :func:`partial_pools`).  No count, rate, limit or assessability flag is computed here.

Cell ids.  ``arm=<A-H>`` followed by the factors the arm has, in the order rho, rel_x, rel_y (arm H: rel), omega
(arm A), pi (arm E), J (arm G), each value as the key types it: the integer 0 for rho = 0 and omega = 0, a float
otherwise (``rel_x=0.1`` for the level 0.10, ``pi=0.1`` for 0.10), J an integer.  :attr:`Cell.factors` holds these
typed values; the fields ``rho``, ``omega`` and the reliabilities are floats for arithmetic.

Replicates.  R as ``sim.assoc_grid`` states it, with one exception: the 12 arm-E cells with the bootstrap run at
R = 750 in place of 700 (:data:`R_E_BOOT`), an author decision of 2026-11-20 recorded in the public decision log
as row ``sim_cap_02``; the six point-only arm-E cells keep 500.

Readings, where the texts leave a choice:

* arm H stores N1, P and P-pig50 for each of its pairs and no other method: the sentence 'Arm H runs N1, P and
  P-pig50 for the pairs (C, L) and (L, M)' of ``sim.assoc_methods`` is read as the list of the arm's methods, and
  'point methods run in every replicate of every cell' as the point methods that a cell has;
* in arm E the estimator is its latent form: P-latent takes the place of P, P-split is the per-split form of
  P-latent, and P-RIN and N1 to N3 run on the observed scores;
* the methods of a cell are stored in the order of :data:`METHODS`, and in arm H pair by pair;
* the class belongs to the cell: every row of a class-D cell is class D;
* the arm-C cells at rho = 0.2 have the bootstrap and are class P (descriptive), as the key states;
* in the cost projection a_cell enters the bootstrap term only, as the key writes it, and the calibration term
  counts the arm-H levels and cells of the grid (2 and 4).

Not written here: the timing rule and the cut order of ``sim.assoc_grid`` (the timing labels exist, nothing else),
the design-expected counts E_c of ``assoc.kappa_se_rule`` and the level pools that depend on them
(``sagmb.sim.c4_model`` with the realised sizes; :func:`pool_label` and :func:`by_level` serve them), and the
thresholds of assessability of each rule.
"""
from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache

from sagmb.sim import labels

COMPONENT = "assoc"
WIDTH = labels.rep_width(COMPONENT)     # digits of rep<iiii> (largest R - 1 = 2,499)
WIDTH_SPLIT = 2                         # digits of .split.r<rr>
WIDTH_BOOT = 3                          # digits of .boot.b<bbb>
N_SPLITS = 50                           # donor-half splits per replicate (assoc.splits)
B_BOOT = 500                            # bootstrap replicates of P (assoc.bootstrap)
B_N3 = 200                              # reweightings of N3 (sim.assoc_methods)

ARMS = ("A", "B", "C", "D", "E", "F", "G", "H")
J_CANDIDATES = (5, 8, 12, 16)           # J candidates of sim.assoc_structure
J_MAIN = 5                              # main structure: E4 at J* = 5
MAIN_MIN_SIZE = 500                     # |E4(J*)| below it: the main structure is E4 at J = 5
G_MIN_SIZE = 200                        # arm G runs on E4(J) with at least this many edges

# factor levels as the key types them: the integer 0, floats otherwise
LEVELS = (0.10, 0.15, 0.25, 0.50, 0.80)
RHO_A = (0, 0.1, 0.2, 0.3, 0.5)
PAIRS_A = ((0.10, 0.10), (0.15, 0.15), (0.25, 0.25), (0.50, 0.50), (0.80, 0.80), (0.10, 0.80), (0.15, 0.80),
           (0.25, 0.80))
OMEGA_A = (0, 0.3)
PAIRS_A_OMEGA_BOOT = ((0.10, 0.10), (0.25, 0.25), (0.50, 0.50))     # boot at omega = 0.3
PAIRS_EQUAL = ((0.25, 0.25), (0.50, 0.50))                          # arms B, C, D and F
PAIRS_E = ((0.25, 0.80), (0.50, 0.50))                              # (rel_X, latent rel_Y)
PAIRS_G = ((0.25, 0.25), (0.50, 0.50), (0.10, 0.80))
REL_H = (0.25, 0.50)
PREVALENCES = (0.05, 0.10, 0.25)        # arm-E prevalences, the candidates of entry 11
H_PAIRS = ("CL", "LM")                  # the pairs (C, L) and (L, M) of an arm-H cell

SHARES = (0.2, 0.1, 0.7)                # TF, target and edge variance shares
SHARES_F = (0.4, 0.2, 0.4)
DELTA_B = 0.3
PSI_D = 0.3
R_E_BOOT_KEY = 700                      # arm-E boot cells as sim.assoc_grid states them
R_E_BOOT = 750                          # ... as they run (decision row sim_cap_02)

METHODS = ("N1", "N2", "N3", "P", "P-split", "P-pig50", "P-latent", "P-RIN", "P-partial-half", "P-partial-full",
           "MoM")
BOOT_METHODS = ("P", "P-latent", "P-partial-half")          # the methods of the companion table
PIG50_ARMS = ("A", "F", "G", "H")

# arm-H calibration and truths (sim.assoc_dgp)
H_CALIB_LEVEL_REPS = 200                # calibration replicates per level, for lambda and sigma_M
H_CALIB_PROPERTIES = 2                  # C (lambda) and M (sigma_M)
H_CALIB_CELL_REPS = 100                 # calibration replicates per cell, for sigma_L
H_BISECTION_STEPS = 10                  # 'at most 10 bisection steps' of the cost projection
H_TRUTH_DRAWS = 100

# cost projection (sim.assoc_grid)
T_POINT = 0.015                         # seconds per replicate next to the 50 split evaluations
T_PIG50 = 0.063                         # seconds per replicate of P-pig50
F1_ESTIMATE_CPU_H = 29.8                # the estimate the key prints
N_TIMING = 5                            # timing-only datasets of the timing cell
TIMING_CELL = "arm=A,rho=0,rel_x=0.25,rel_y=0.25,omega=0"

# rules
FLOOR_CANDIDATES = LEVELS               # candidates r of entry 10
CLAIM_RHO = 0.2                         # a unit at rho = 0.2 also has an equivalence-claim rate
CLAIM_LEVEL_MIN = 0.50                  # claim band of entry 10: level >= max(r, 0.50)
NONCOVERAGE, EQ_CLAIM = "noncoverage", "eq_claim"
CLOPPER_PEARSON, KORN_GRAUBARD = "Clopper-Pearson", "Korn-Graubard"
ENTRY_FLOOR = "assoc_reliability_floor"                     # first app key of entry 10 without 'app.'
ENTRY_KAPPA = "assoc_kappa_se"                              # ... of entry 12
POOL_METHODS = ("P", "P-latent")


# ----------------------------------------------------------------------------
# Cells
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Cell:
    """A design cell of ``sim.assoc_grid``.

    ``factors`` are the ordered (name, value) pairs of the cell id, 'arm' first, typed as the id writes them;
    ``rel_y`` is the latent reliability in arm E, and ``rel_x == rel_y`` is the reliability of each of the three
    properties in arm H.  ``boot``: the cell has the bootstrap; ``cls``: 'D' or 'P'.  ``structure`` is the J of
    the E4 structure the cell runs on (the main structure, or the J of an arm-G cell).  ``shares`` are the TF,
    target and edge variance shares; ``delta`` (arm B), ``psi`` (arm D) and ``omega`` (arm A) are 0 elsewhere;
    ``pi`` is None outside arm E.  ``a_cell`` is the cost factor of the key: 2 in arms B and H, 0.75 in arm E,
    |E4(J)| / |E4(J*)| in arm G, 1 otherwise.  ``pairs``: ('CL', 'LM') in arm H, ('',) elsewhere.
    """
    arm: str
    factors: tuple[tuple[str, object], ...]
    cell_id: str
    rho: float
    rel_x: float
    rel_y: float
    R: int
    boot: bool
    cls: str
    structure: int
    shares: tuple[float, float, float]
    delta: float
    psi: float
    omega: float
    pi: float | None
    a_cell: float
    pairs: tuple[str, ...]

    @property
    def label(self) -> str:
        """The cell label ``sim.assoc.<cell id>``: the dataset label without ``.rep<iiii>``, the name of the
        cell's record store."""
        return labels.cell_label(COMPONENT, None, self.cell_id)

    @property
    def level(self) -> float:
        """The design level min(rel_X, rel_Y)."""
        return min(self.rel_x, self.rel_y)

    @property
    def main(self) -> bool:
        """True when the cell runs on the main structure (every arm but G)."""
        return self.arm != "G"

    @property
    def J(self) -> int | None:
        """The factor J of an arm-G cell, None elsewhere."""
        return self.structure if self.arm == "G" else None

    @property
    def estimator(self) -> str:
        """The form of the estimator in the cell: 'P-latent' in arm E, 'P' elsewhere."""
        return "P-latent" if self.arm == "E" else "P"

    def value(self, name: str):
        """The value of a factor of the cell id, typed as the id writes it."""
        for k, v in self.factors:
            if k == name:
                return v
        raise KeyError(f"cell {self.cell_id} has no factor {name!r}")


def _make(arm: str, rho, x: float, y: float, R: int, boot: bool, structure: int, omega=None, pi=None,
          a_cell: float | None = None) -> Cell:
    factors: list[tuple[str, object]] = [("arm", arm), ("rho", rho)]
    factors += [("rel", x)] if arm == "H" else [("rel_x", x), ("rel_y", y)]
    if arm == "A":
        factors.append(("omega", omega))
    if arm == "E":
        factors.append(("pi", pi))
    if arm == "G":
        factors.append(("J", structure))
    if a_cell is None:
        a_cell = {"B": 2.0, "H": 2.0, "E": 0.75}.get(arm, 1.0)
    return Cell(arm=arm, factors=tuple(factors), cell_id=labels.cell_id(factors), rho=float(rho), rel_x=float(x),
                rel_y=float(y), R=R, boot=boot, cls="D" if boot and arm != "C" else "P", structure=structure,
                shares=SHARES_F if arm == "F" else SHARES, delta=DELTA_B if arm == "B" else 0.0,
                psi=PSI_D if arm == "D" else 0.0, omega=float(omega) if arm == "A" else 0.0,
                pi=float(pi) if arm == "E" else None, a_cell=float(a_cell),
                pairs=H_PAIRS if arm == "H" else ("",))


def _arm_a(J: int) -> list[Cell]:
    """80 cells; 27 with the bootstrap: omega = 0 at rho 0 and 0.2 (8 pairs) and at rho 0.5 (the 5 equal pairs),
    omega = 0.3 at rho 0 and 0.2 for three equal pairs.  R = 1,000 in the 19 boot cells of level <= 0.25, 500
    elsewhere."""
    out = []
    for rho, (x, y), omega in itertools.product(RHO_A, PAIRS_A, OMEGA_A):
        if omega == 0:
            boot = rho in (0, 0.2) or (rho == 0.5 and x == y)
        else:
            boot = rho in (0, 0.2) and (x, y) in PAIRS_A_OMEGA_BOOT
        out.append(_make("A", rho, x, y, 1000 if boot and min(x, y) <= 0.25 else 500, boot, J, omega=omega))
    return out


def _arm_b(J: int) -> list[Cell]:
    """4 cells with the bootstrap (P and P-partial-half): R = 2,500 at (0.25, 0.25) and 1,000 at (0.50, 0.50)."""
    return [_make("B", rho, x, y, 2500 if x == 0.25 else 1000, True, J)
            for rho, (x, y) in itertools.product((0, 0.2), PAIRS_EQUAL)]


def _arm_c(J: int) -> list[Cell]:
    """4 cells, R = 500; the bootstrap at rho = 0.2 (descriptive)."""
    return [_make("C", rho, x, y, 500, rho == 0.2, J) for rho, (x, y) in itertools.product((0.1, 0.2), PAIRS_EQUAL)]


def _arm_d(J: int) -> list[Cell]:
    """6 point-only cells, R = 500."""
    return [_make("D", rho, x, y, 500, False, J) for rho, (x, y) in itertools.product((0, 0.2, 0.5), PAIRS_EQUAL)]


def _arm_e(J: int) -> list[Cell]:
    """18 cells: the bootstrap (P-latent) at rho 0 and 0.2 (12 cells, R = 750 by row sim_cap_02; the key states
    700), point only at rho = 0.5 (6 cells, R = 500)."""
    out = []
    for pi, rho, (x, y) in itertools.product(PREVALENCES, (0, 0.2, 0.5), PAIRS_E):
        boot = rho != 0.5
        out.append(_make("E", rho, x, y, R_E_BOOT if boot else 500, boot, J, pi=pi))
    return out


def _arm_f(J: int) -> list[Cell]:
    """4 cells with the bootstrap: R = 1,000 at (0.25, 0.25) and 500 at (0.50, 0.50)."""
    return [_make("F", rho, x, y, 1000 if x == 0.25 else 500, True, J)
            for rho, (x, y) in itertools.product((0, 0.2), PAIRS_EQUAL)]


def _arm_g(sizes: tuple[tuple[int, float], ...], J_main: int) -> list[Cell]:
    """rho = 0 at three pairs on each arm-G structure, with the bootstrap, R = 200; a_cell = |E4(J)| / |E4(J*)|."""
    size = dict(sizes)
    return [_make("G", 0, x, y, 200, True, J, a_cell=size[J] / size[J_main])
            for (x, y), J in itertools.product(PAIRS_G, _g_structures(sizes, J_main))]


def _arm_h(J: int) -> list[Cell]:
    """4 cells with the bootstrap: R = 1,000 at rel 0.25 and 500 at rel 0.50; each gives the pairs CL and LM."""
    return [_make("H", rho, rel, rel, 1000 if rel == 0.25 else 500, True, J)
            for rho, rel in itertools.product((0, 0.2), REL_H)]


_FIXED = {"A": _arm_a, "B": _arm_b, "C": _arm_c, "D": _arm_d, "E": _arm_e, "F": _arm_f, "H": _arm_h}


def _sizes(e4_sizes: Mapping[int, float], J_main: int) -> tuple[tuple[int, float], ...]:
    """|E4(J)| of every J candidate as a sorted tuple (the cache key of the registry)."""
    if J_main not in J_CANDIDATES:
        raise ValueError(f"the main structure is E4 at one of J = {J_CANDIDATES}, not {J_main!r}")
    missing = [J for J in J_CANDIDATES if J not in e4_sizes]
    if missing:
        raise ValueError(f"|E4(J)| is needed at every J candidate; missing J = {missing}")
    if not e4_sizes[J_main] > 0:
        raise ValueError(f"|E4({J_main})| must be positive, not {e4_sizes[J_main]!r}")
    return tuple((J, float(e4_sizes[J])) for J in J_CANDIDATES)


def _g_structures(sizes: tuple[tuple[int, float], ...], J_main: int) -> tuple[int, ...]:
    return tuple(J for J, n in sizes if J != J_main and n >= G_MIN_SIZE)


def main_structure(j_star: int, e4_sizes: Mapping[int, float]) -> int:
    """The J of the main structure (``sim.assoc_structure``): J*, or 5 when |E4(J*)| < 500."""
    if j_star not in J_CANDIDATES:
        raise ValueError(f"J* is one of {J_CANDIDATES}, not {j_star!r}")
    return j_star if e4_sizes[j_star] >= MAIN_MIN_SIZE else 5


def arm_g_structures(e4_sizes: Mapping[int, float], J_main: int = J_MAIN) -> tuple[int, ...]:
    """The J of the arm-G structures: every J candidate other than the main structure with |E4(J)| >= 200."""
    return _g_structures(_sizes(e4_sizes, J_main), J_main)


@lru_cache(maxsize=None)
def _registry(sizes: tuple[tuple[int, float], ...] | None, J_main: int) -> tuple[Cell, ...]:
    out: list[Cell] = []
    for arm in ARMS:
        if arm == "G":
            out += _arm_g(sizes, J_main) if sizes is not None else []
        else:
            out += _FIXED[arm](J_main)
    return tuple(out)


def cells(e4_sizes: Mapping[int, float] | None = None, J_main: int = J_MAIN, arm: str | None = None
          ) -> tuple[Cell, ...]:
    """The cells of the grid in the order of the arms, each arm in the factor order of the key.

    ``e4_sizes`` maps every J candidate (5, 8, 12, 16) to |E4(J)|; ``J_main`` is the J of the main structure.
    Arm G then runs on every other J with |E4(J)| >= 200.  Without sizes the cells of arms A to F and H are
    returned (120 cells).  ``arm`` selects one arm."""
    if J_main not in J_CANDIDATES:
        raise ValueError(f"the main structure is E4 at one of J = {J_CANDIDATES}, not {J_main!r}")
    if arm is not None and arm not in ARMS:
        raise ValueError(f"not an arm: {arm!r}")
    reg = _registry(None if e4_sizes is None else _sizes(e4_sizes, J_main), J_main)
    return reg if arm is None else tuple(c for c in reg if c.arm == arm)


def cell(cell_id: str, e4_sizes: Mapping[int, float] | None = None, J_main: int = J_MAIN) -> Cell:
    """The cell with this id (KeyError when the grid has none; an arm-G cell needs the sizes)."""
    for c in cells(e4_sizes, J_main):
        if c.cell_id == cell_id:
            return c
    raise KeyError(f"no cell {cell_id!r} in the grid" + ("" if e4_sizes is not None else " without arm G"))


def timing_cell() -> Cell:
    """The arm-A boot cell (rho = 0, (0.25, 0.25), omega = 0) whose timing-only datasets the key names."""
    return cell(TIMING_CELL)


# ----------------------------------------------------------------------------
# Methods (sim.assoc_methods)
# ----------------------------------------------------------------------------


def methods(c: Cell) -> tuple[str, ...]:
    """The methods of a cell in the order they are stored (the order of ``METHODS``).

    N1, N2, N3, P and P-split in every cell of arms A to G, with P-latent in place of P in arm E (P-split is
    then its per-split form) and P-RIN next to it; MoM in arm A; P-pig50 in the boot cells of arms A, F, G and
    H; P-partial-half and P-partial-full in arm B; arm H: N1, P and P-pig50 (for each pair)."""
    if c.arm == "H":
        have = {"N1", "P", "P-pig50"}
    else:
        have = {"N1", "N2", "N3", "P-split", c.estimator}
        if c.arm == "A":
            have.add("MoM")
        if c.arm == "B":
            have |= {"P-partial-half", "P-partial-full"}
        if c.arm == "E":
            have.add("P-RIN")
        if c.boot and c.arm in PIG50_ARMS:
            have.add("P-pig50")
    return tuple(m for m in METHODS if m in have)


def boot_methods(c: Cell) -> tuple[str, ...]:
    """The methods of a cell that run the bootstrap (B = 500): P in a boot cell (P-latent in arm E), with
    P-partial-half in arm B; none in a point-only cell.  In arm C (rho = 0.2) the bootstrap is descriptive."""
    if not c.boot:
        return ()
    return tuple(m for m in methods(c) if m in BOOT_METHODS)


def rows(c: Cell) -> tuple[tuple[str, str], ...]:
    """The (method, pair) rows of a replicate of the cell, pair by pair, the methods in their stored order."""
    return tuple((m, pair) for pair in c.pairs for m in methods(c))


def boot_rows(c: Cell) -> tuple[tuple[str, str], ...]:
    """The (method, pair) rows with the bootstrap: the rows of the cell in the companion table."""
    return tuple((m, pair) for pair in c.pairs for m in boot_methods(c))


# ----------------------------------------------------------------------------
# Labels (sim.streams, sim.assoc_grid, sim.assoc_dgp)
# ----------------------------------------------------------------------------


def _typed(v):
    """A rho or omega as the cell ids type it: the integer 0, a float otherwise."""
    return 0 if v == 0 else float(v)


def _snap(v, grid: Sequence[float], what: str) -> float:
    """The member of ``grid`` equal to ``v`` up to 1e-9, so that a value read from a table is written as the
    design types it."""
    for g in grid:
        if abs(float(v) - g) < 1e-9:
            return g
    raise ValueError(f"{what} is one of {tuple(grid)}, not {v!r}")


def dataset_label(c: Cell, r: int) -> str:
    """The data stream of replicate ``r``: ``sim.assoc.<cell id>.rep<iiii>``."""
    return labels.dataset_label(COMPONENT, None, c.cell_id, r, WIDTH)


def timing_label(c: Cell, r: int) -> str:
    """Timing-only dataset ``r`` of a cell: ``sim.assoc.<cell id>.timing<r>``, never a replicate stream."""
    return labels.timing_label(c.label, r)


def split_label(dataset: str, s: int) -> str:
    """The stream of split ``s`` (0 to 49) of a dataset: ``<dataset label>.split.r<rr>``."""
    if not 0 <= s < N_SPLITS:
        raise ValueError(f"a split index is 0 to {N_SPLITS - 1}, not {s!r}")
    return labels.sub(dataset, "split", labels.indexed("r", s, WIDTH_SPLIT))


def boot_label(dataset: str, b: int) -> str:
    """The stream of bootstrap replicate ``b`` (0 to 499) of a dataset: ``<dataset label>.boot.b<bbb>``."""
    if not 0 <= b < B_BOOT:
        raise ValueError(f"a bootstrap index is 0 to {B_BOOT - 1}, not {b!r}")
    return labels.sub(dataset, "boot", labels.indexed("b", b, WIDTH_BOOT))


def split_labels(dataset: str) -> tuple[str, ...]:
    """The 50 split streams of a dataset."""
    return tuple(split_label(dataset, s) for s in range(N_SPLITS))


def boot_labels(dataset: str) -> tuple[str, ...]:
    """The 500 bootstrap streams of a dataset."""
    return tuple(boot_label(dataset, b) for b in range(B_BOOT))


def n3_label(dataset: str) -> str:
    """The stream of the reweightings of N3: ``<dataset label>.N3``."""
    return labels.sub(dataset, "N3")


def mcboot_label(c: Cell, *tokens) -> str:
    """Monte Carlo resampling of the cell's replicates for a reported interval:
    ``sim.assoc.<cell id>.mcboot[.<table or quantity>]``."""
    return labels.mcboot_label(c.label, *tokens)


def h_calib_label(rel: float, rho=None) -> str:
    """The arm-H calibration streams of ``sim.assoc_dgp``: ``sim.assoc.H.calib.rel=<rel>`` (lambda and sigma_M of
    a level, ``rho`` None) and ``sim.assoc.H.calib.rho=<rho>,rel=<rel>`` (sigma_L of a cell), the values written
    as in the cell ids."""
    factors: list[tuple[str, object]] = [("rel", _snap(rel, REL_H, "an arm-H reliability"))]
    if rho is not None:
        factors.insert(0, ("rho", _typed(_snap(rho, (0.0, 0.2), "an arm-H rho"))))
    return labels.sub(labels.cell_label(COMPONENT, "H"), "calib", labels.cell_id(factors))


H_TRUTH = labels.sub(labels.cell_label(COMPONENT, "H"), "truth")    # 'sim.assoc.H.truth': the arm-H truths


def unit_id(cell_id: str, pair: str = "") -> str:
    """A unit of a rule as the outcome file and the streams write it: the cell id, with ``:CL`` or ``:LM`` for a
    pair of an arm-H cell."""
    if pair not in ("",) + H_PAIRS:
        raise ValueError(f"a pair is 'CL', 'LM' or empty, not {pair!r}")
    return f"{cell_id}:{pair}" if pair else cell_id


def split_unit_id(unit: str) -> tuple[str, str]:
    """(cell id, pair) of a unit id; the pair is empty without a suffix."""
    head, sep, pair = unit.rpartition(":")
    return (head, pair) if sep and pair in H_PAIRS else (unit, "")


def pool_label(method: str, level: float) -> str:
    """The level pool of entry 12: ``pool=P,level=<l>`` or ``pool=P-latent,level=<l>``, <l> in shortest
    round-trip decimal (``pool=P,level=0.1``)."""
    if method not in POOL_METHODS:
        raise ValueError(f"a level pool is of {POOL_METHODS}, not {method!r}")
    return labels.cell_id((("pool", method), ("level", _snap(level, LEVELS, "a design level"))))


def _unit_token(unit) -> str:
    """The <unit> of a ``switch.assoc_kappa_se`` stream from a :class:`Unit`, a :class:`Cell` or a string."""
    token = unit.unit_id if isinstance(unit, Unit) else unit.cell_id if isinstance(unit, Cell) else unit
    if not isinstance(token, str):
        raise ValueError(f"not a unit: {unit!r}")
    if token.startswith("pool="):
        parsed = dict(labels.parse_cell_id(token))
        if tuple(parsed) != ("pool", "level") or pool_label(parsed["pool"], parsed["level"]) != token:
            raise ValueError(f"not a level pool: {token!r}")
        return token
    cid, pair = split_unit_id(token)
    factors = labels.parse_cell_id(cid)
    if factors[0][0] != "arm" or factors[0][1] not in ARMS or (factors[0][1] == "H") != bool(pair):
        raise ValueError(f"not a unit of the grid: {token!r}")
    return token


def kappa_mcboot_label(unit) -> str:
    """The resampling stream of a unit of entry 12: ``switch.assoc_kappa_se.<unit>.mcboot``, <unit> a cell id, a
    cell id with ``:CL`` or ``:LM`` (arm H), or a level pool (:func:`pool_label`)."""
    return labels.switch_label(ENTRY_KAPPA, _unit_token(unit))


# the stream of the operating characteristic of entry 10 recomputed at the realised assessable counts
FLOOR_OC_MCBOOT = labels.switch_label(ENTRY_FLOOR, "oc")            # 'switch.assoc_reliability_floor.oc.mcboot'


# ----------------------------------------------------------------------------
# Units and pools of the four rules (register entries 10 to 13)
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Unit:
    """A unit of a rule: a boot cell, or one pair of an arm-H cell, read through one bootstrapped method."""
    cell: Cell
    pair: str = ""
    method: str = "P"

    @property
    def unit_id(self) -> str:
        return unit_id(self.cell.cell_id, self.pair)

    @property
    def arm(self) -> str:
        return self.cell.arm

    @property
    def rho(self) -> float:
        return self.cell.rho

    @property
    def level(self) -> float:
        """The design level min(rel_X, rel_Y) (the latent rel_Y in arm E)."""
        return self.cell.level

    @property
    def R(self) -> int:
        return self.cell.R

    @property
    def claim(self) -> bool:
        """True in a rho = 0.2 unit, whose equivalence-claim rate a rule reads next to its non-coverage."""
        return self.cell.rho == CLAIM_RHO


@dataclass(frozen=True)
class Pool:
    """The units that a criterion of a rule reads for one decision ('noncoverage' or 'eq_claim').

    ``veto`` False: the events of the units are pooled and the upper limit of the pooled rate is compared with
    the bound.  ``veto`` True: each unit is read alone (its lower limit).  ``limit`` names the interval: Korn-
    Graubard over replicate clusters for a pool that holds arm-H units, Clopper-Pearson otherwise and for every
    unit of a veto."""
    entry: int
    criterion: str
    name: str
    decision: str
    units: tuple[Unit, ...]
    veto: bool = False

    @property
    def has_arm_h(self) -> bool:
        return any(u.arm == "H" for u in self.units)

    @property
    def limit(self) -> str:
        return KORN_GRAUBARD if self.has_arm_h and not self.veto else CLOPPER_PEARSON

    @property
    def key(self) -> tuple[str, str]:
        """(criterion, decision), unique within the pools of one candidate."""
        return self.criterion, self.decision


def _floor(floor) -> float | None:
    """A floor as a candidate of entry 10; None for the value 'none' (None or the string)."""
    if floor is None or floor == "none":
        return None
    return _snap(floor, FLOOR_CANDIDATES, "a floor")


def _units(cs, method: str) -> tuple[Unit, ...]:
    return tuple(Unit(c, pair, method) for c in cs for pair in c.pairs)


def _criteria(entry: int, us: Sequence[Unit], bands: Sequence[tuple[str, str, str, Sequence[Unit]]],
              veto: str) -> tuple[Pool, ...]:
    """Criterion (i) (non-coverage over ``us``, claim rate over their rho = 0.2 units), the bands given, and
    the veto over ``us`` for both decisions."""
    claim = tuple(u for u in us if u.claim)
    out = [Pool(entry, "i", "pooled", NONCOVERAGE, tuple(us)), Pool(entry, "i", "pooled", EQ_CLAIM, claim)]
    out += [Pool(entry, crit, name, decision, tuple(units)) for crit, name, decision, units in bands]
    out += [Pool(entry, veto, "veto", NONCOVERAGE, tuple(us), True), Pool(entry, veto, "veto", EQ_CLAIM, claim, True)]
    return tuple(out)


# entry 10 -------------------------------------------------------------------


@lru_cache(maxsize=None)
def floor_units() -> tuple[Unit, ...]:
    """The 39 units of entry 10: every boot cell of arms A (both omega), F and H, an arm-H cell once per pair;
    7, 5, 13, 11 and 3 units at the levels 0.10, 0.15, 0.25, 0.50 and 0.80."""
    return _units((c for c in cells() if c.boot and c.arm in ("A", "F", "H")), "P")


def departure_level(r: float) -> float | None:
    """The lowest level of arms F and H that is >= r (0.25 for r <= 0.25, 0.50 for r = 0.50); None at r = 0.80,
    where criterion (iii) does not apply."""
    r = _snap(r, FLOOR_CANDIDATES, "a candidate")
    above = [lv for lv in REL_H if lv >= r]
    return min(above) if above else None


def floor_pools(r: float) -> tuple[Pool, ...]:
    """The pools of criteria (i) to (v) of ``assoc.reliability_floor_rule`` at candidate ``r``; every pool is
    read over the replicates assessable at r.

    (i) non-coverage over every unit and claim rate over every rho = 0.2 unit; (ii) near-floor band: non-coverage
    over the arm-A units of level <= r; (iii) departure band: non-coverage over the arm-F and arm-H units at
    :func:`departure_level` (absent at r = 0.80); (iv) claim band: claim rate over the rho = 0.2 units of level
    >= max(r, 0.50); (v) veto: every unit, and every rho = 0.2 unit for its claim rate."""
    r = _snap(r, FLOOR_CANDIDATES, "a candidate")
    us = floor_units()
    bands = [("ii", "near_floor", NONCOVERAGE, [u for u in us if u.arm == "A" and u.level <= r])]
    lv = departure_level(r)
    if lv is not None:
        bands.append(("iii", "departure", NONCOVERAGE, [u for u in us if u.arm in ("F", "H") and u.level == lv]))
    bands.append(("iv", "claim_band", EQ_CLAIM, [u for u in us if u.claim and u.level >= max(r, CLAIM_LEVEL_MIN)]))
    return _criteria(10, us, bands, "v")


# entry 11 -------------------------------------------------------------------


def m_latent_units(floor=FLOOR_CANDIDATES[0]) -> tuple[Unit, ...]:
    """The units of entry 11: the 12 arm-E P-latent boot cells whose latent min(rel_X, rel_Y) >= the floor (all
    12 at a floor <= 0.25, the six (0.50, 0.50) cells at 0.50, none at 0.80 or 'none')."""
    f = _floor(floor)
    if f is None:
        return ()
    return _units((c for c in cells(arm="E") if c.boot and c.level >= f), "P-latent")


def m_latent_pools(floor, pi: float) -> tuple[Pool, ...]:
    """The pools of criteria (i) to (iii) of ``assoc.m_latent_rule`` for the prevalence candidate ``pi`` at a
    floor: (i) the units with prevalence >= pi (non-coverage; claim rate of their rho = 0.2 units); (ii) band:
    non-coverage over the units with prevalence = pi; (iii) veto over the units with prevalence >= pi.  Empty
    when no unit qualifies at the floor."""
    pi = _snap(pi, PREVALENCES, "a prevalence candidate")
    us = [u for u in m_latent_units(floor) if u.cell.pi >= pi]
    if not us:
        return ()
    return _criteria(11, us, [("ii", "band", NONCOVERAGE, [u for u in us if u.cell.pi == pi])], "iii")


# entry 12 -------------------------------------------------------------------


def kappa_cells(floor, e4_sizes: Mapping[int, float], J_main: int = J_MAIN) -> tuple[Unit, ...]:
    """The P cells of entry 12 at a floor: the rho = 0 boot cells of arms A (both omega), F, G and H (each pair)
    with min(rel_X, rel_Y) >= the floor.  Arm G needs the sizes |E4(J)| (:func:`cells`)."""
    f = _floor(floor)
    if f is None:
        return ()
    return _units((c for c in cells(e4_sizes, J_main)
                   if c.boot and c.rho == 0 and c.arm in ("A", "F", "G", "H") and c.level >= f), "P")


def kappa_latent_cells(floor, pi_min) -> tuple[Unit, ...]:
    """The P-latent cells of entry 12: the rho = 0 arm-E boot cells with latent min(rel) >= the floor and
    pi >= pi_min; none when the floor or pi_min is 'none'."""
    if pi_min is None or pi_min == "none":
        return ()
    pi_min = _snap(pi_min, PREVALENCES, "a prevalence candidate")
    return tuple(u for u in m_latent_units(floor) if u.rho == 0 and u.cell.pi >= pi_min)


def by_level(units: Sequence[Unit]) -> dict[float, tuple[Unit, ...]]:
    """The units grouped by design level, levels ascending: the members of each level pool of entry 12."""
    out: dict[float, list[Unit]] = {}
    for u in units:
        out.setdefault(u.level, []).append(u)
    return {lv: tuple(out[lv]) for lv in sorted(out)}


# entry 13 -------------------------------------------------------------------


def partial_units(floor=FLOOR_CANDIDATES[0]) -> tuple[Unit, ...]:
    """The units of entry 13: the 4 arm-B P-partial-half boot cells with min(rel_X, rel_Y) >= the floor (all 4
    at a floor <= 0.25, the two (0.50, 0.50) cells at 0.50, none at 0.80 or 'none')."""
    f = _floor(floor)
    if f is None:
        return ()
    return _units((c for c in cells(arm="B") if c.level >= f), "P-partial-half")


def partial_band(floor) -> tuple[Unit, ...]:
    """The band of criterion (ii) of ``assoc.partial_rule``: the units at the lowest design reliability among
    those that qualify at the floor."""
    us = partial_units(floor)
    return tuple(u for u in us if u.level == min(v.level for v in us))


def partial_pools(floor) -> tuple[Pool, ...]:
    """The pools of criteria (i) to (iii) of ``assoc.partial_rule`` at a floor: (i) every unit (non-coverage;
    claim rate of the rho = 0.2 units); (ii) :func:`partial_band`; (iii) veto.  Empty when no unit qualifies."""
    us = partial_units(floor)
    if not us:
        return ()
    return _criteria(13, us, [("ii", "band", NONCOVERAGE, partial_band(floor))], "iii")


# ----------------------------------------------------------------------------
# Counts and the cost projection (sim.assoc_grid)
# ----------------------------------------------------------------------------


def counts(e4_sizes: Mapping[int, float] | None = None, J_main: int = J_MAIN) -> dict:
    """Counts of the grid for checking: cells, cells with the bootstrap, replicates, replicates with the
    bootstrap, bootstrap runs (a replicate counted once per bootstrapped method and pair), and
    ``by_arm[arm] = (cells, boot cells, replicates)``.  At most 129 cells, 62 of them with the bootstrap."""
    cs = cells(e4_sizes, J_main)
    by_arm = {a: (sum(c.arm == a for c in cs), sum(c.boot for c in cs if c.arm == a),
                  sum(c.R for c in cs if c.arm == a)) for a in ARMS}
    return {"cells": len(cs), "boot_cells": sum(c.boot for c in cs), "replicates": sum(c.R for c in cs),
            "boot_replicates": sum(c.R for c in cs if c.boot), "boot_runs": sum(c.R * len(boot_rows(c)) for c in cs),
            "by_arm": by_arm}


def cost_breakdown(t_split: float, e4_sizes: Mapping[int, float], J_main: int = J_MAIN,
                   grid: Sequence[Cell] | None = None) -> dict[str, float]:
    """The terms of the cost projection of ``sim.assoc_grid`` in CPU-hours, for ``t_split`` seconds per split
    evaluation of one pair on the main structure.

    * ``boot``: the sum over the boot cells of R (2 B + 50) t_split a_cell, with a_cell = 2 in arms B and H, 0.75
      in arm E, |E4(J)| / |E4(J*)| in arm G and 1 otherwise;
    * ``point``: the sum over the point-only cells of R (50 t_split + 0.015 s);
    * ``pig50``: 63 ms per replicate of the boot cells of arms A, F, G and H;
    * ``h_calibration``: (levels x 2 properties x 200 + arm-H cells x 100) calibration replicates x 10 bisection
      steps x 50 split evaluations at t_split;
    * ``total``: their sum.

    ``grid`` replaces the cells of ``cells(e4_sizes, J_main)`` (for a projection at other R)."""
    cs = cells(e4_sizes, J_main) if grid is None else tuple(grid)
    evaluations = 2 * B_BOOT + N_SPLITS
    boot = sum(c.R * evaluations * t_split * c.a_cell for c in cs if c.boot)
    point = sum(c.R * (N_SPLITS * t_split + T_POINT) for c in cs if not c.boot)
    pig50 = sum(c.R * T_PIG50 for c in cs if "P-pig50" in methods(c))
    arm_h = [c for c in cs if c.arm == "H"]
    replicates = (len({c.rel_x for c in arm_h}) * H_CALIB_PROPERTIES * H_CALIB_LEVEL_REPS
                  + len(arm_h) * H_CALIB_CELL_REPS)
    calibration = replicates * H_BISECTION_STEPS * N_SPLITS * t_split
    out = {"boot": boot / 3600, "point": point / 3600, "pig50": pig50 / 3600, "h_calibration": calibration / 3600}
    out["total"] = sum(out.values())
    return out


def projected_cpu_hours(t_split: float, e4_sizes: Mapping[int, float], J_main: int = J_MAIN) -> float:
    """The projected CPU-hours of the C4 simulation (the formula of ``sim.assoc_grid``) at ``t_split`` seconds
    per split evaluation and the sizes |E4(J)|; the key's own estimate is 29.8 and its threshold 1.5 times
    that."""
    return cost_breakdown(t_split, e4_sizes, J_main)["total"]
