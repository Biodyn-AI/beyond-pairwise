"""Design cells of the C1 simulation study: a registry of plain data, built from the frozen key texts alone.

The simulator and the tables code read this module.  It holds the 463 design cells of the 13 scenario families,
their replicate counts, and for every cell its analysis plan: the rows (method, scale) of ``sim.replicate_policy``
with the replicates on which each runs, its class (D, C or P) and the role that a C1 switching rule gives it.  It
reads no data file and enforces nothing.

Keys followed:

* ``sim.cond_generator`` and ``sim.streams``: the scenario tokens, the cell ids and the dataset label of replicate
  r, ``sim.cond.<scenario>.<cell id>.rep<rrrr>``, without the scenario token where the cell id begins with
  ``arm=`` (the cells of S3, S5 and the misspecification arms); the sub-stream tokens of the methods;
* ``sim.cond_s0``, ``sim.cond_s1``, ``sim.cond_s2``, ``sim.cond_s2b``, ``sim.cond_s3``, ``sim.cond_s4a``,
  ``sim.cond_s4b``, ``sim.cond_s5``, ``sim.cond_s6``, ``sim.cond_compositional``, ``sim.cond_run``,
  ``sim.cond_misspec`` and ``sim.cond_dvar``: the cells, their R, their scales and their classes;
* ``sim.cond_methods``, with ``cond.size_formula`` (M0b in S0, S1, S2 and the run arm), ``cond.memento`` and
  ``cond.lung`` (the replication count of the lung-like arm): the cells and replicates of each method;
* ``sim.replicate_policy``: a row is a (design cell, method, scale); one cell may hold rows of different R;
  class C needs at least 1,000 replicates;
* ``cond.j_min_rule`` with ``sim.cond_j_min_size``, ``cond.l_scale_switch`` and ``cond.fdr_claim_rule``: the rows
  that the three C1 switching rules read (rung, check, named and veto cells);
* ``sim.cond_sequencing``: the scenarios of step 1 and those that run at the provisional J* (step 3);
* ``sim.cond_metrics``: the summary table of each scenario.

The replicate ranges are those that the design keys state.  The timing probe and the reductions of
``sim.cond_compute`` are not part of this registry.

Readings, where the texts are silent: a method runs in the cells whose design key reports it or that
``sim.cond_methods`` names for it (PB1, HKSJ and M3 in S0 only; M0 in S0, S2 and S5; M0b where a key names it);
the comparators that no key gives a scale run on scale O; 'the first 1,000 replicates' of a cell with fewer are
all of its replicates; 'R = 1,000 on scales O and D' of an S1 cell with 3,000 datasets is its first 1,000; a row
that no rule reads in a cell that a rule names takes the class its replicate count allows.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

from sagmb.sim import labels

COMPONENT = "cond"
WIDTH = 4                           # digits of r: the width of the largest C1 R - 1, 2,999 (sim.cond_generator)

KEYS = {                            # scenario token -> design key, in the order of sim.cond_generator
    "s0": "sim.cond_s0", "s1": "sim.cond_s1", "s2": "sim.cond_s2", "s2b": "sim.cond_s2b", "s3": "sim.cond_s3",
    "s4a": "sim.cond_s4a", "s4b": "sim.cond_s4b", "s5": "sim.cond_s5", "s6": "sim.cond_s6",
    "comp": "sim.cond_compositional", "run": "sim.cond_run", "misspec": "sim.cond_misspec",
    "dvar": "sim.cond_dvar",
}
SCENARIOS = tuple(KEYS)
TABLES = {                          # scenario token -> summary table of sim.cond_metrics
    "s0": "sim_cond_size", "misspec": "sim_cond_size", "dvar": "sim_cond_varcal", "s1": "sim_cond_scale",
    "s2": "sim_cond_mixture", "s2b": "sim_cond_mixture", "s3": "sim_cond_power", "s4a": "sim_cond_power",
    "s4b": "sim_cond_fdr", "s5": "sim_cond_plasmode", "s6": "sim_cond_cluster", "comp": "sim_cond_comp",
    "run": "sim_cond_run",
}

# sim.cond_sequencing: step (1), every scenario that does not need J_min; step (3), S4b and S5 on E1 at J*
STEP_1 = ("s0", "s1", "s2", "s2b", "s3", "s4a", "s6", "comp", "run", "misspec", "dvar")
STEP_3 = ("s4b", "s5")
STEPS = {1: STEP_1, 3: STEP_3}

# the three C1 switching rules (sim.switch_register entries 1 to 3) and the roles they give to rows
J_MIN = "cond.j_min_rule"           # roles 'rung' (J = 4, 8, 12) and 'check' (J = 5, 16), on M2-O
L_SCALE = "cond.l_scale_switch"     # roles 'named' (24 cells) and 'veto' (42 cells), on M2-L
FDR_CLAIM = "cond.fdr_claim_rule"   # roles 'named' (S4b T0 to T3, the S5 null arm) and 'veto' (the S5 null arm)
RULES = (J_MIN, L_SCALE, FDR_CLAIM)
J_MIN_RUNGS = {4: 5, 8: 8, 12: 12}  # rung J -> the J_min that its pass gives, in the order of cond.j_min_rule
J_MIN_PROTECTED = 16                # J_min when no rung passes
J_MIN_CHECKS = (5, 16)              # check cells of sim.cond_j_min_size; they enter no rung

# method names as the keys write them, then the names of three rows that one design key each defines
METHODS = ("M0", "M0b", "M1", "PB1", "HKSJ", "M2-O", "M2-D", "M2-L", "M2-L2", "CWB", "M3", "memento")
RUN_SPLIT = "run-split placebo"     # sim.cond_run: run 1 against run 2 in each unit, cell-level 1/(n - 3) test
REPLICATION = "replication count"   # sim.cond_s5, lung-like arm: the replication count of cond.lung
DVAR = "D-var"                      # sim.cond_dvar: the unit study, no stage 2
DVAR_ESTIMATES = ("1/(n - 3)", "1.06/(n - 3)", "Bonett-Wright", "jackknife", "jackknife before floor")
RAW = "raw"                         # scale token of memento, which runs on raw counts (cond.memento)
STREAM_TOKENS = ("jk", "cwb", "m1", "m3", "memento", "kmeans", "half", "alt", "truth", "vhat")

# constants that a design key states for every cell of its scenario, in the generator's names; 'pair' is the
# median pair where the key names it or names no other pair or detection (the default of sim.cond_generator;
# in S1 'unless the factor changes it')
FIXED = {
    "s1": (("J", 16), ("nbar", 200), ("tau", 0.05), ("pair", "median")),
    "s2": (("J", 16), ("nbar", 200), ("tau", 0.05), ("rho0", 0), ("pair", "median")),
    "s2b": (("J", 16), ("nbar", 200), ("tau", 0.05), ("pair", "median")),
    "s3": (("rho0", 0.3),),
    "s4a": (("J", 16), ("nbar", 200), ("tau", 0.05)),
    "s4b": (("tau", 0.05),),
    "s5": (("tau", 0.05), ("tau_run", 0.02), ("rho0", 0.3)),
    "s6": (("J", 16), ("nbar", 200), ("tau", 0.05)),
    "comp": (("J", 16), ("nbar", 200), ("tau", 0.05), ("pair", "median")),
    "run": (("tau", 0.05), ("rho0", 0.3), ("pair", "median")),
    "misspec": (("nbar", 200), ("tau", 0.05), ("pair", "median")),
}


class Role(NamedTuple):
    """The role of a row in a switching rule: ``rule`` is the rule key, ``role`` rung, check, named or veto."""
    rule: str
    role: str


@dataclass(frozen=True)
class Row:
    """A row of ``sim.replicate_policy``: one method on one scale in one design cell.

    It runs on the first ``n`` replicates of its cell (``replicates``).  ``cls`` is its class, D, C or P.
    ``roles`` are the roles that the switching rules give it (empty unless ``cls`` is D).  ``analysis`` separates
    two rows of one method and scale: lib_nondom and lib_all in the compositional arm, cluster and oracle in S6.
    """
    method: str
    scale: str
    n: int
    cls: str
    roles: tuple[Role, ...] = ()
    analysis: str = ""

    @property
    def replicates(self) -> range:
        return range(self.n)

    def has_role(self, rule: str, role: str | None = None) -> bool:
        return any(x.rule == rule and role in (None, x.role) for x in self.roles)


@dataclass(frozen=True)
class Cell:
    """A design cell: ``scenario`` token, ordered ``factors`` (name, value), ``cell_id`` in the grammar of
    ``sim.streams``, the number ``R`` of replicate datasets and the analysis plan ``rows``.  ``fixed`` holds the
    constants that the design key states for every cell of the scenario."""
    scenario: str
    factors: tuple[tuple[str, object], ...]
    cell_id: str
    R: int
    rows: tuple[Row, ...]
    fixed: tuple[tuple[str, object], ...] = ()

    @property
    def key(self) -> str:
        """The design key of the cell's scenario."""
        return KEYS[self.scenario]

    def value(self, name: str):
        """The value of a factor of the cell, or of a constant of its scenario."""
        for k, v in self.factors + self.fixed:
            if k == name:
                return v
        raise KeyError(f"{self.scenario} cell {self.cell_id} has no value {name!r}")

    def label(self, r: int) -> str:
        """Dataset stream label of replicate ``r`` (``sim.cond_generator``): the scenario token is left out
        where the cell id begins with ``arm=``."""
        scenario = None if self.cell_id.startswith("arm=") else self.scenario
        return labels.dataset_label(COMPONENT, scenario, self.cell_id, r, WIDTH)

    @property
    def stem(self) -> str:
        """The cell label: the dataset label without ``.rep<r>`` (``sim.streams``)."""
        return self.label(0)[: -len(".rep") - WIDTH]

    def stream(self, r: int, *tokens: str) -> str:
        """Sub-stream of replicate ``r``: ``<data stream>.<token>`` (tokens: ``STREAM_TOKENS``)."""
        return labels.sub(self.label(r), *tokens)

    def mcboot(self, *tokens: str) -> str:
        """Label of the replicate bootstrap of the cell: ``<cell label>.mcboot[.<table or quantity>]``."""
        return labels.sub(self.stem, "mcboot", *tokens)

    def row(self, method: str, scale: str | None = None, analysis: str | None = None) -> Row:
        """The one row of the cell with this method (and scale, and analysis, where given)."""
        found = [x for x in self.rows if x.method == method and scale in (None, x.scale)
                 and analysis in (None, x.analysis)]
        if len(found) != 1:
            raise KeyError(f"{len(found)} rows ({method}, {scale}, {analysis}) in {self.scenario} {self.cell_id}")
        return found[0]

    def rows_at(self, r: int) -> tuple[Row, ...]:
        """The rows that run on replicate ``r``."""
        return tuple(x for x in self.rows if r < x.n)


# ----------------------------------------------------------------------------
# rows
# ----------------------------------------------------------------------------


def _by_count(n: int) -> str:
    """Class of a row that no rule reads and whose key gives it none: C at >= 1,000 replicates, otherwise P
    (``sim.cond_methods``; ``sim.replicate_policy`` (C) needs R >= 1,000)."""
    return "C" if n >= 1000 else "P"


def _free(method: str, scale: str, n: int) -> Row:
    """A row that no rule reads, on the first ``n`` replicates, with the class that ``n`` allows."""
    return Row(method, scale, n, _by_count(n))


def _m2(scales: tuple[str, ...], n: int, cls: str) -> list[Row]:
    return [Row(f"M2-{s}", s, n, cls) for s in scales]


def _cell(scenario: str, factors: tuple, R: int, rows: list[Row], cell_id: str | None = None) -> Cell:
    """A cell whose id is its name (S4a, S4b) or its factor values written ``<factor>=<value>``, joined by ','."""
    cid = labels.cell_id(factors) if cell_id is None else cell_id
    return Cell(scenario, tuple(factors), cid, R, tuple(rows), FIXED.get(scenario, ()))


# ----------------------------------------------------------------------------
# S0 (sim.cond_s0, sim.cond_j_min_size, cond.l_scale_switch, sim.cond_methods)
# ----------------------------------------------------------------------------

S0_J = (4, 5, 6, 8, 12, 16, 24)
S0_NBAR = (50, 200, 800)
S0_TAU = (0, 0.05, 0.10, 0.20)      # typed as the key types them; 0.10 and 0.20 are written 0.1 and 0.2 in an id
S0_RHO0 = (0, 0.3)
S0_PAIR = ("median", "low")


def _s0_R(J: int, nbar: int, tau, pair: str) -> int | None:
    """R of the S0 cell at a grid point, None where the grid point is no cell (cells (a), (b) and (c))."""
    if tau > 0.10:                                  # (c) tau = 0.20: every J and nbar at the median pair
        return 500 if pair == "median" else None
    if J in J_MIN_RUNGS or J in J_MIN_CHECKS:       # (a), (b): median pair, and low pair at nbar 50 and 200
        return 3000 if pair == "median" or nbar in (50, 200) else None
    if pair != "median":                            # (c) J = 6 and 24 at the median pair
        return None
    return 1000 if J == 6 else 500


def _s0_rows(J: int, nbar: int, tau, rho0, pair: str, R: int) -> list[Row]:
    ruled = tau <= 0.10 and (J in J_MIN_RUNGS or J in J_MIN_CHECKS)        # the 150 rule and check cells
    if ruled:                                       # class D on scale O (sim.switch_register entry 1)
        rows = [Row("M2-O", "O", R, "D", (Role(J_MIN, "rung" if J in J_MIN_RUNGS else "check"),))]
    else:                                           # J = 6 at tau <= 0.10: C; J = 24 and tau = 0.20: P
        rows = [Row("M2-O", "O", R, _by_count(R))]
    rows.append(Row("M2-D", "D", min(500, R), "P"))                        # scale D: the first 500 replicates
    # scale L: the 54 class-D cells of cond.l_scale_switch, 12 named (every replicate) and 42 veto (first 500)
    read = ruled and J in (8, 12, 16) and (nbar in (200, 800) if pair == "median" else nbar == 200)
    if read and J == 16 and pair == "median":
        rows.append(Row("M2-L", "L", R, "D", (Role(L_SCALE, "named"),)))
    elif read:
        rows.append(Row("M2-L", "L", 500, "D", (Role(L_SCALE, "veto"),)))
    else:                                           # the J = 5 cells included: read descriptively, class P
        rows.append(Row("M2-L", "L", min(500, R), "P"))
    rows += [_free(m, "O", R) for m in ("M0", "M0b", "PB1", "HKSJ", "M3")]
    rows.append(_free("CWB", "O", min(1000, R)))                           # first 1,000 replicates of every cell
    if nbar == 200 and J in (8, 16) and pair == "median":
        if rho0 == 0.3:                             # M1: every tau, first 1,000 replicates
            rows.append(_free("M1", "O", min(1000, R)))
        if tau <= 0.10:                             # memento: tau in {0, 0.05, 0.10}, both rho0, first 500
            rows.append(_free("memento", RAW, min(500, R)))
    return rows


def _s0() -> list[Cell]:
    out = []
    for J, nbar, tau, rho0, pair in itertools.product(S0_J, S0_NBAR, S0_TAU, S0_RHO0, S0_PAIR):
        R = _s0_R(J, nbar, tau, pair)
        if R is not None:
            factors = (("J", J), ("nbar", nbar), ("tau", tau), ("rho0", rho0), ("pair", pair))
            out.append(_cell("s0", factors, R, _s0_rows(J, nbar, tau, rho0, pair, R)))
    return out


# ----------------------------------------------------------------------------
# S1 to S3
# ----------------------------------------------------------------------------


def _s1() -> list[Cell]:
    """15 cells; scales L and L2 at R = 3,000 and scales O and D on the first 1,000 replicates in the 12 cells of
    factors (i)-(iii) and the baseline, which are the named S1 cells of ``cond.l_scale_switch`` on scale L;
    R = 1,000 on every scale under factor (iv); every other row of the key is class C."""
    out = []
    for factor, rho0 in itertools.product(("i", "ii", "iii", "iv", "baseline"), (0, 0.3, 0.6)):
        named = factor != "iv"
        R = 3000 if named else 1000
        rows = _m2(("O", "D"), 1000, "C")
        rows.append(Row("M2-L", "L", R, "D", (Role(L_SCALE, "named"),)) if named else Row("M2-L", "L", R, "C"))
        rows.append(Row("M2-L2", "L2", R, "C"))                            # M2-L2 in S1 only
        rows += [_free("M0b", "O", 1000), _free("CWB", "O", 1000), _free("memento", RAW, 500)]
        out.append(_cell("s1", (("factor", factor), ("rho0", rho0)), R, rows))
    return out


def _s2() -> list[Cell]:
    """3 cells, R = 1,000, scales O, D, L, class C; M0 (states 1 and 2) and M0b on scale O."""
    rows = _m2(("O", "D", "L"), 1000, "C") + [_free("M0", "O", 1000), _free("M0b", "O", 1000)]
    return [_cell("s2", (("Delta_mix", d),), 1000, rows) for d in (0.5, 1.0, 2.0)]


def _s2b() -> list[Cell]:
    """12 cells, R = 500, scales O, D, L, class P; M0b and M2 for the state-1 contrast."""
    rows = _m2(("O", "D", "L"), 500, "P") + [_free("M0b", "O", 500)]
    grid = itertools.product((0.5, 1.0), (0, 0.3), (0, 0.5, 1.0))
    return [_cell("s2b", (("Delta_sub", d), ("rho0", rho0), ("s_pi", s)), 500, rows) for d, rho0, s in grid]


def _s3() -> list[Cell]:
    """82 cells on scales O and L: 72 full (R = 500, class P), 6 half-donor (R = 500, class P) and the 4 cells
    of the boundary arm at delta_1 = m = 0.1 (R = 1,000, class C)."""
    full = [(J, nbar, tau) for J in (4, 8, 12, 16) for nbar in (50, 200) for tau in (0.05, 0.10)]
    full += [(J, 800, 0.05) for J in (8, 16)]
    grid = [("full", d, *x) for d in (0.05, 0.15, 0.20, 0.30) for x in sorted(full)]
    grid += [("half", d, J, 200, 0.05) for d in (0.15, 0.20, 0.30) for J in (8, 16)]
    grid += [("boundary", 0.1, J, 200, 0.05) for J in (5, 8, 12, 16)]
    out = []
    for arm, delta, J, nbar, tau in grid:
        R, cls = (1000, "C") if arm == "boundary" else (500, "P")
        factors = (("arm", arm), ("delta_1", delta), ("J", J), ("nbar", nbar), ("tau", tau))
        out.append(_cell("s3", factors, R, _m2(("O", "L"), R, cls)))
    return out


# ----------------------------------------------------------------------------
# S4a, S4b, S5, S6
# ----------------------------------------------------------------------------


def _s4a() -> list[Cell]:
    """Cells A (every edge null) and B, R = 200, class P; the 200 edges are analysed on scale O."""
    return [_cell("s4a", (("cell", name),), 200, _m2(("O",), 200, "P"), cell_id=name) for name in ("A", "B")]


S4B_CAP_R = {"T2": 255, "T3": 128}  # decision row sim_cap_01 (the key text states 100 each)


def _s4b() -> list[Cell]:
    """Truth cells T0 and T1 (R = 2,000), T2 (R = 255) and T3 (R = 128) on scale O: the named cells of
    ``cond.fdr_claim_rule``, class D."""
    out = []
    # sim.cond_s4b states R = 100 for T2 and T3; the decision row sim_cap_01, written with the F1 sections,
    # raises them to 255 and 128 for both families
    for name, R in (("T0", 2000), ("T1", 2000), ("T2", S4B_CAP_R["T2"]), ("T3", S4B_CAP_R["T3"])):
        rows = [Row("M2-O", "O", R, "D", (Role(FDR_CLAIM, "named"),))]
        out.append(_cell("s4b", (("truth", name),), R, rows, cell_id=name))
    return out


def _s5() -> list[Cell]:
    """Three arms.  null (R = 2,000): its M2-O row is the named cell of ``cond.fdr_claim_rule`` (ii) and the veto
    cell of its point_null clause (class D).  alt and lung: R = 500, class P.  The null and alt arms are analysed
    as the application on scales O and L with M0 and M0b; the lung-like arm gives the replication count of
    ``cond.lung``, whose outputs are on scale O.  CWB: the first 1,000 replicates of every S5 cell; memento: the
    first 500 of the null arm."""
    null = [Row("M2-O", "O", 2000, "D", (Role(FDR_CLAIM, "named"), Role(FDR_CLAIM, "veto"))),
            _free("M2-L", "L", 2000), _free("M0", "O", 2000), _free("M0b", "O", 2000),
            _free("CWB", "O", 1000), _free("memento", RAW, 500)]
    alt = _m2(("O", "L"), 500, "P") + [_free(m, "O", 500) for m in ("M0", "M0b", "CWB")]
    lung = _m2(("O",), 500, "P") + [Row(REPLICATION, "O", 500, "P"), _free("CWB", "O", 500)]
    plan = (("null", 2000, null), ("alt", 500, alt), ("lung", 500, lung))
    return [_cell("s5", (("arm", arm),), R, rows) for arm, R, rows in plan]


def _s6() -> list[Cell]:
    """8 cells, R = 500, class P: M2-O with the cluster states and, in the same replicate, with the true states
    (oracle)."""
    rows = [Row("M2-O", "O", 500, "P", analysis=a) for a in ("cluster", "oracle")]
    grid = itertools.product((0, 1.0), ("with", "without"), (0, 0.3))
    return [_cell("s6", (("Delta_ab", d), ("arm", arm), ("rho0", rho0)), 500, rows) for d, arm, rho0 in grid]


# ----------------------------------------------------------------------------
# compositional, run and misspecification arms; D-var
# ----------------------------------------------------------------------------


def _comp() -> list[Cell]:
    """2 cells, R = 1,000, class C; each replicate is analysed twice, with lib_nondom and with lib_all."""
    rows = []
    for analysis in ("lib_nondom", "lib_all"):
        rows.append(Row("M0b", "O", 1000, "C", analysis=analysis))
        rows += [Row(f"M2-{s}", s, 1000, "C", analysis=analysis) for s in ("O", "D", "L")]
    return [_cell("comp", (("rho0", rho0),), 1000, rows) for rho0 in (0, 0.3)]


def _run() -> list[Cell]:
    """12 cells, R = 1,000, scale O, class C: M0b, M2-O and the simulated run-split placebo."""
    rows = [Row("M0b", "O", 1000, "C"), Row("M2-O", "O", 1000, "C"), Row(RUN_SPLIT, "O", 1000, "C")]
    grid = itertools.product((8, 16), (200, 800), (0, 0.02, 0.05))
    return [_cell("run", (("J", J), ("nbar", nbar), ("tau_run", t)), 1000, rows) for J, nbar, t in grid]


def _misspec() -> list[Cell]:
    """4 cells per arm (zip, gamma), R = 1,000, scales O, D, L, class C."""
    rows = _m2(("O", "D", "L"), 1000, "C")
    grid = itertools.product(("zip", "gamma"), (8, 16), (0, 0.3))
    return [_cell("misspec", (("arm", arm), ("J", J), ("rho0", rho0)), 1000, rows) for arm, J, rho0 in grid]


DVAR_N = (50, 100, 200, 500)
DVAR_PAIRS = ((0.05, 0.05), (0.2, 0.2), (0.5, 0.5), (0.9, 0.9), (0.05, 0.5), "low", "median")
DVAR_RHO = (0, 0.3, 0.6)


def dvar_pair_token(pair) -> str:
    """A D-var detection pair as its cell id writes it: low, median, or its two detections joined by '_'."""
    return pair if isinstance(pair, str) else "_".join(labels.value_token(d) for d in pair)


def dvar_detections(cell: Cell) -> tuple[float, float] | None:
    """(d_a, d_b) of a D-var cell, None for the low and median pairs, whose detections the calibration gives."""
    token = cell.value("pair")
    return tuple(float(x) for x in token.split("_")) if "_" in token else None


def _dvar() -> list[Cell]:
    """84 cells, R = 2,000, scales O, D, L, class P: one block per replicate, the variance estimates
    ``DVAR_ESTIMATES`` against the Monte Carlo variance of zeta-hat."""
    rows = [Row(DVAR, s, 2000, "P") for s in ("O", "D", "L")]
    grid = itertools.product(DVAR_N, DVAR_PAIRS, DVAR_RHO)
    return [_cell("dvar", (("n", n), ("pair", dvar_pair_token(p)), ("rho", rho)), 2000, rows) for n, p, rho in grid]


_BUILDERS = {"s0": _s0, "s1": _s1, "s2": _s2, "s2b": _s2b, "s3": _s3, "s4a": _s4a, "s4b": _s4b, "s5": _s5,
             "s6": _s6, "comp": _comp, "run": _run, "misspec": _misspec, "dvar": _dvar}


# ----------------------------------------------------------------------------
# lookups
# ----------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _registry() -> dict[str, tuple[Cell, ...]]:
    return {s: tuple(_BUILDERS[s]()) for s in SCENARIOS}


@lru_cache(maxsize=None)
def _index() -> dict[tuple[str, str], Cell]:
    return {(c.scenario, c.cell_id): c for c in cells()}


def cells(scenario: str | None = None) -> tuple[Cell, ...]:
    """The cells of one scenario, or of every scenario in the order of ``SCENARIOS``."""
    reg = _registry()
    if scenario is None:
        return tuple(c for s in SCENARIOS for c in reg[s])
    return reg[scenario]


def cell(scenario: str, cell_id: str) -> Cell:
    """The cell of a scenario with this cell id (KeyError when there is none)."""
    return _index()[(scenario, cell_id)]


def plan(c: Cell) -> tuple[Row, ...]:
    """The analysis plan of a cell: its rows (method, scale), each with its replicates, class and roles."""
    return c.rows


def n_datasets(scenario: str | None = None) -> int:
    """Number of replicate datasets: the sum of R over the cells."""
    return sum(c.R for c in cells(scenario))


def rule_rows(rule: str, role: str | None = None) -> tuple[tuple[Cell, Row], ...]:
    """The (cell, row) pairs that a switching rule reads, in one role or in any."""
    return tuple((c, x) for c in cells() for x in c.rows if x.has_role(rule, role))


def rule_cells(rule: str, role: str | None = None) -> tuple[Cell, ...]:
    """The cells with a row that a switching rule reads, in one role or in any."""
    return tuple(c for c, _ in rule_rows(rule, role))


def j_min_cells(J: int) -> tuple[Cell, ...]:
    """The 30 cells of a rung (J = 4, 8, 12) or of a check (J = 5, 16) of ``cond.j_min_rule``."""
    return tuple(c for c in rule_cells(J_MIN) if c.value("J") == J)


def needs_j_star(c: Cell) -> bool:
    """True for the cells that run on E1 at the provisional J* (S4b and S5, ``sim.cond_sequencing`` step 3)."""
    return c.scenario in STEP_3


def step_cells(step: int) -> tuple[Cell, ...]:
    """The cells of sequencing step 1 (before J*) or 3 (at J*), in the scenario order of the key."""
    return tuple(c for s in STEPS[step] for c in cells(s))
