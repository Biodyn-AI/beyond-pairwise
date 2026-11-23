"""Design of the C2 simulation study: designs, focal cells, pair layout, method rows, replicate counts, labels.

Plain data built from the frozen key texts; the module reads no file and draws nothing.

Keys followed:

* ``sim.leadlag_core``: the core design (Beta(0.6, 1.6) time density, n = 3,000, D = 8 equal donors, Cramer's
  V = 0.25, NB size 5, focal detection 0.30, B_plasma inputs), its 20 profile x mechanism cells and M_flat (P_f = 4
  and 8: 88 pairs), R = 100, the three pseudotime modes, class X;
* ``sim.leadlag_ofat``: ofat1 to ofat9, each the core with one change (:data:`OFAT`), six mechanisms (48 pairs),
  gene-split mode, R = 100, class X;
* ``sim.leadlag_mimic``: mimic_B_plasma (R = 250), mimic_mono_macro (R = 50) and fullmimic_B_plasma (R = 100),
  with n from the lineage (:func:`n_cells`), the lineage's donors, 100 pairs per dataset and the disjoint TF sets
  of the four delay-0 mechanisms (:func:`pairs`);
* ``sim.leadlag_mechanisms``: 50 TF sets per profile and 50 target sets per (profile, mechanism); replicate r
  uses the sets (r P_f + i) mod 50 (:func:`set_index`);
* ``sim.leadlag_m10``: the six cells of the global-test design with R = 1,085 (null) and 200 (alternative), a
  replicate index of 4 digits, and the sizes of its pools;
* ``sim.leadlag_tier2``: core_n10000, mimic_AT2_AT1 and fullmimic_mono_macro, marked tier 2 (the count-split
  designs are not in this registry);
* ``sim.leadlag_methods`` with ``sim.leadlag_pseudotime_modes``: the method rows of each design and mode with
  their B (:func:`methods`), the first-100 rule of the mimic designs, the half-samples (S_sim and kinds);
* ``sim.leadlag_root``: the pseudo-state shares of the lineage whose inputs a design takes (:func:`root_shares`);
* ``sim.replicate_policy`` with ``sim.leadlag_switch_inputs``, ``leadlag.lambda_rule``, ``leadlag.m7_calls_rule``
  and ``leadlag.theta_s_rule``: the rows that the three C2 rules read (:func:`rule_rows`) and the class D, X or P
  of a row (:func:`row_class`);
* ``sim.leadlag_streams`` with ``sim.streams`` and ``sim.leadlag_mc_ci``: every stream label, built on
  ``sagmb.sim.labels`` (:func:`dataset_label`, :class:`Streams`, :func:`design_stream`, :func:`m10_stream`,
  :func:`mcboot_label`).

Layout of a dataset's focal pairs (:func:`pairs`).  The cells come in the factor order of the cell id, profile
then mechanism: sigmoid with each mechanism in the order of ``MECHANISMS``, pulse likewise, M_flat last.  Within
a cell the slots i = 0..P_f - 1 follow.  The pair index is the position in this list, the same in every
replicate; only the set indices change with r.  Pair i of a cell takes TF set j and target set j of the same
index, because a target set is calibrated against the TF set of its index: j = (r P_f + i) mod 50, and in the
delay-0 mechanisms of the mimic designs j = (4 r P_f + k P_f + i) mod 50 with k = 0 (M_ident), 1 (M_aff),
2 (M_hill02), 3 (M_hill08).  M_flat has no profile and its own 50 TF and 50 target sets.

Names.  A focal cell is written ``profile=<p>,mechanism=<m>`` (``mechanism=M_flat`` for M_flat;
``profile=pooled,mechanism=<m>`` for both profiles of a mechanism).  The pooled cells of the rules are
``pool=delay0``, ``pool=landmark``, ``pool=landmark,profile=pulse,mechanism=<m>`` and
``pool=landmark,profile=sigmoid`` (the reported row).  The alternative cells of the global-test design are stored
and seeded as ``H1_002``, ``H1_005`` and ``H1_010``, because a label takes no '.' in a cell name; tables print
the names of the keys, ``H1_0.02``, ``H1_0.05`` and ``H1_0.10`` (:class:`M10Cell`).  The modes are written as the
tables write them: ``oracle``, ``gene-split``, ``in-sample``; ``two-group`` marks the rows on the two-group
placebo ordering of a mimic design, which is not a pseudotime mode.

Stores.  The focal cells of a design share its datasets, so a design has one record store,
``sim.leadlag.<design>``; each cell of the global-test design has its own datasets and its own store,
``sim.leadlag.m10.<cell>`` (:class:`Block`, :func:`blocks`).

Not written here: the plasmode and its labels, the count-split designs with the suffix ``.split``, and the timing
probe with the reductions of ``sim.leadlag_compute`` (every row runs at the R of its design key).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral

from sagmb.leadlag import streams as app
from sagmb.sim import labels

COMPONENT = "leadlag"
WIDTH = 3                           # digits of rep<rrr> (largest R - 1 = 249)
WIDTH_M10 = 4                       # digits of rep<rrrr> in the global-test design (largest R - 1 = 1,084)

ORACLE, GENE_SPLIT, IN_SAMPLE = "oracle", "gene-split", "in-sample"
MODES = (ORACLE, GENE_SPLIT, IN_SAMPLE)         # pseudotime modes (sim.leadlag_pseudotime_modes)
TWO_GROUP = "two-group"             # 'mode' of the rows on the two-group placebo ordering of a mimic design

WINDOWS = app.WINDOWS               # candidate lag windows Lambda: every statistic is computed at each
BANDWIDTHS = app.BANDWIDTHS         # bandwidths h of the curves
LAMBDA_DEFAULT = 0.10               # the default of leadlag.lambda_rule
H = 0.05                            # the bandwidth of every run unless a row names others
window_token = app.window_token     # L005, L010, L020
bandwidth_token = app.bandwidth_token           # h0025, h005, h010
KINDS = app.KINDS                   # half kinds: donor, cell

PROFILES = ("sigmoid", "pulse")
POOLED = "pooled"                   # profile value of the row of both profiles of a mechanism
DELAY0 = ("M_ident", "M_aff", "M_hill02", "M_hill08")       # the pooled delay-0 mechanisms, k = 0..3
FLAT = "M_flat"
MECHANISMS = DELAY0 + ("M_del002", "M_del005", "M_del010", "M_kin002", "M_kin005", "M_unrel", FLAT)
N_SETS = 50                         # TF sets per profile and target sets per (profile, mechanism)

# laws of the generator that a design key states as numbers (sim.leadlag_core, sim.leadlag_ofat)
BETA = (0.6, 1.6)                   # time density of the core
NB_SIZE = 5
SPARSE_WINDOW = (0.35, 0.55)        # ofat2: the window of tau
SPARSE_SHARE = 0.0025               # ofat2: share of the cells inside it
ZERO_INFLATION = 0.1                # ofat7: probability of an extra zero, every gene
RHO_LIB = 0.365                     # ofat8: correlation of log library and u* (printed S1 value of B_plasma)
NONLIBRARY_SHARE = (0.369, 0.581)   # ofat9: f_i rises linearly in u* between these (printed S1 values)
LIBRARIES = ("lib_nondom", "lib_all")           # ofat9 is analysed with both; lib_nondom is primary

# the one changed factor of each one-factor design, as (field of Design, value)
OFAT = {1: ("density", "uniform"), 2: ("density", "sparse_window"), 3: ("n", 1000), 4: ("donors", 1),
        5: ("cramers_v", 0.60), 6: ("focal_detection", 0.10), 7: ("zero_inflation", ZERO_INFLATION),
        8: ("library", "depth_trend"), 9: ("library", "compositional")}

# Monte Carlo sizes per dataset (sim.leadlag_methods, sim.leadlag_m10)
B_NULL = 200                        # draws of every null and bootstrap method of the core, one-factor and mimic rows
M10_H = 20                          # Besag-Clifford stopping: exceedances
M10_B_MAX = 1999                    # Besag-Clifford stopping: largest number of permutations
M10U_SETS = 200                     # sets of uniformly drawn pool genes of M10u
M10_BOOT = 500                      # draws of the pigeonhole and of the target-only bootstrap interval
FIRST = 100                         # 'the first 100 datasets of a mimic design' also run M6, M3 and the placebo

# sizes of the global-test design (sim.leadlag_m10)
M10_TARGETS = 100                   # screened E2 targets of the fixed graph
M10_TF_SETS = 300                   # pre-calibrated TF sets (stream .tf_pool)
M10_POOL_SETS = 4000                # pre-calibrated ordering-type sets (stream .pool)
M10_LATE_SETS = 2000                # pre-calibrated late sigmoids of H0_late (stream .late)
M10_POOL_GENES = 2000               # non-target pool genes per replicate
M10_SELECT_CANDIDATES = 3000        # ordering-type candidates per replicate of H0_select
M10_CONTROLS = 3                    # controls m per target
M10_DECOYS = 3                      # decoys r per TF

CORE_METHODS = ("M1", "M2", "M3", "M4", "M5", "M5z", "M6", "M11", "M12", "M13")
OFAT_METHODS = ("M1", "M3", "M6")
M10_TESTS = ("M10", "M10_TF", "M10_pair")       # gene-level or pair-level permutation with sequential stopping
DRAWING = CORE_METHODS              # methods with a stream '<dataset>.<method>'
REFERENCES = ("kish", "donors", "satterthwaite", "normal")  # t at D_Kish - 1 (primary), t at D - 1, ...
SIZE_FORMULA = "size_formula"       # variant of the M3 rows at the two other bandwidths (leadlag.size_formula)
CURVES = ("adjusted",)              # donor-adjusted curves
BOTH_CURVES = ("adjusted", "unadjusted")        # the two-group placebo runs with both

DESIGN_STREAMS = ("calib", "genes", "focal")
M10_STREAMS = ("graph", "tf_pool", "pool", "late", "responders")
M10_SUFFIXES = ("tfs", "reg", "select", "match", "decoy", "m10u", "pigeonhole", "targetboot")

RULES = {4: "leadlag.lambda_rule", 5: "leadlag.m7_calls_rule", 6: "leadlag.theta_s_rule"}
POOL_DELAY0 = "pool=delay0"
POOL_LANDMARK = "pool=landmark"
LANDMARK_SIGMOID = "pool=landmark,profile=sigmoid"
PROFILE_DIFF = "profile_diff"       # contrast token of the profile difference of sim.leadlag_core


# ----------------------------------------------------------------------------
# Lineages and designs
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Lineage:
    """The values of a real lineage that the design keys print (S1 values of the reference run): ``n_cells`` the
    cells with a finite full-data DPT (N_L), ``donors`` (D_L), ``n_ordering`` the ordering genes (n_O), and the
    root- and terminal-state cell shares ``q_root`` and ``q_term`` of ``sim.leadlag_root``."""
    name: str
    n_cells: int
    donors: int
    n_ordering: int
    q_root: float
    q_term: float


LINEAGES = {x.name: x for x in (Lineage("B_plasma", 31779, 16, 3052, 0.597, 0.403),
                                Lineage("mono_macro", 18641, 12, 3050, 0.389, 0.431),
                                Lineage("AT2_AT1", 2794, 4, 3270, 0.716, 0.284))}


@dataclass(frozen=True)
class Design:
    """A design of the C2 simulation.

    ``kind``: 'core', 'ofat', 'mimic', 'fullmimic' or 'm10'.  ``key``: its design key.  ``lineage``: the lineage
    whose inputs it takes.  ``R``: replicate datasets (None for m10, whose cells have their own R).  ``modes``:
    its pseudotime modes.  Geometry: ``n`` cells with ``n_rule`` 'fixed', 'quarter' (round(N_L / 4, -2)) or
    'full' (N_L); ``donors`` of ``donor_sizes`` 'equal' or 'lineage'; the time ``density`` 'beta', 'uniform',
    'sparse_window' or 'lineage' (cells copied from the lineage); the target ``cramers_v`` of donor x decile of
    u* (None without a kappa: one donor, or the lineage's own donor mix); the ``library`` law 'lognormal',
    'depth_trend', 'compositional' or 'lineage'; ``focal_detection`` (None where each focal set draws its
    marginals from the lineage); ``zero_inflation``.  ``factor``: the one changed factor of a one-factor design
    as (field, value).  ``params``: the design whose parameter sets it uses (its own name where it draws them;
    m10 takes the ordering genes of the core and draws its own pools on the streams of :func:`m10_stream`).
    ``halves``: (kind, S) of its half-samples.  ``first``: the number of first datasets that also run M6, M3 and
    the two-group placebo (0: none).  ``libraries``: the libraries of the analysis.  ``row_class``: the class of
    ``sim.replicate_policy`` of its rows that no rule reads ('' for m10, where the mode decides).
    """
    name: str
    kind: str
    tier: int
    key: str
    lineage: str
    R: int | None
    modes: tuple[str, ...]
    n: int
    n_rule: str = "fixed"
    donors: int = 8
    donor_sizes: str = "equal"
    density: str = "beta"
    cramers_v: float | None = 0.25
    library: str = "lognormal"
    focal_detection: float | None = 0.30
    zero_inflation: float = 0.0
    factor: tuple[str, object] | None = None
    params: str = "core"
    halves: tuple[tuple[str, int], ...] = ()
    first: int = 0
    libraries: tuple[str, ...] = LIBRARIES[:1]
    row_class: str = "X"

    @property
    def label(self) -> str:
        """``sim.leadlag.<design>``: the dataset label without ``.rep<rrr>`` and, for m10, without the cell."""
        return labels.cell_label(COMPONENT, self.name)

    @property
    def calibrates_kappa(self) -> bool:
        """True where tau is drawn from the design density with more than one donor: the donor shift kappa is
        then set on the design's own ``.calib`` stream (kappa = 0 when D = 1; no kappa in a mimic design)."""
        return self.density != "lineage" and self.donors > 1

    @property
    def focal_time(self) -> str:
        """The time of the focal profiles: 'u_star' in the mimic designs, 'tau' elsewhere."""
        return "u_star" if self.density == "lineage" else "tau"

    @property
    def extra(self) -> range:
        """The datasets that also run M6, M3 and the two-group placebo (empty outside the mimic designs)."""
        return range(min(self.first, self.R or 0))

    def n_halves(self, kind: str) -> int:
        """S of the half-samples of a kind, 0 where the design has none."""
        return dict(self.halves).get(kind, 0)


def quarter(n_lineage: int) -> int:
    """round(N_L / 4, -2): a quarter of the lineage cells, to hundreds, half up (7,900 and 4,700)."""
    return (int(n_lineage) + 200) // 400 * 100


_CORE = dict(kind="core", tier=1, key="sim.leadlag_core", lineage="B_plasma", R=100, modes=MODES, n=3000)


def _mimic(name: str, lineage: str, R: int, *, full: bool = False, cell_halves: int = 0, donor_halves: int = 100,
           tier: int = 1) -> Design:
    L = LINEAGES[lineage]
    halves = (("donor", donor_halves),) + ((("cell", cell_halves),) if cell_halves else ())
    kind = "fullmimic" if name.startswith("fullmimic") else "mimic"
    return Design(name=name, kind=kind, tier=tier, key="sim.leadlag_mimic" if tier == 1 else "sim.leadlag_tier2",
                  lineage=lineage, R=R, modes=(GENE_SPLIT,) if kind == "fullmimic" else (ORACLE, GENE_SPLIT),
                  n=L.n_cells if full else quarter(L.n_cells), n_rule="full" if full else "quarter",
                  donors=L.donors, donor_sizes="lineage", density="lineage", cramers_v=None, library="lineage",
                  focal_detection=None, params=f"mimic_{lineage}", halves=halves,
                  first=0 if kind == "fullmimic" else FIRST)


@lru_cache(maxsize=None)
def _registry() -> dict[str, Design]:
    out = [Design(name="core", **_CORE)]
    for k, (field, value) in OFAT.items():
        d = dict(_CORE, kind="ofat", key="sim.leadlag_ofat", modes=(GENE_SPLIT,), factor=(field, value))
        d[field] = value
        if field == "donors":                       # kappa = 0 when D = 1: no target for Cramer's V
            d["cramers_v"] = None
        if value == "compositional":                # analysed with lib_nondom and with the all-gene library
            d["libraries"] = LIBRARIES
        out.append(Design(name=f"ofat{k}", **d))
    out += [_mimic("mimic_B_plasma", "B_plasma", 250),
            _mimic("mimic_mono_macro", "mono_macro", 50, cell_halves=100),
            _mimic("fullmimic_B_plasma", "B_plasma", 100, full=True),
            Design(name="m10", **dict(_CORE, kind="m10", key="sim.leadlag_m10", R=None, modes=(ORACLE, GENE_SPLIT),
                                      focal_detection=None, row_class="")),
            # Tier 2 (sim.leadlag_tier2): parameter changes of the designs above
            Design(name="core_n10000", **dict(_CORE, tier=2, key="sim.leadlag_tier2", R=50, n=10000,
                                              modes=(ORACLE, GENE_SPLIT), factor=("n", 10000))),
            _mimic("mimic_AT2_AT1", "AT2_AT1", 100, full=True, cell_halves=50, donor_halves=6, tier=2),
            _mimic("fullmimic_mono_macro", "mono_macro", 100, full=True, tier=2)]
    return {d.name: d for d in out}


DESIGNS = tuple(_registry())                        # Tier 1 in the order of sim.leadlag_streams, then Tier 2
TIER1 = tuple(d.name for d in _registry().values() if d.tier == 1)
TIER2 = tuple(d.name for d in _registry().values() if d.tier == 2)


def design(name: str | Design) -> Design:
    """The design of this name (a :class:`Design` is returned as it is); KeyError when there is none."""
    if isinstance(name, Design):
        return name
    try:
        return _registry()[name]
    except KeyError:
        raise KeyError(f"not a C2 design: {name!r}") from None


def designs(tier: int | None = None) -> tuple[Design, ...]:
    """The designs in the order of ``DESIGNS``; of one tier where given."""
    return tuple(d for d in _registry().values() if tier in (None, d.tier))


def n_cells(name: str | Design, n_lineage: int | None = None) -> int:
    """Cells per dataset: the n of the design key, or the n that its rule gives for a lineage of ``n_lineage``
    cells with a finite full-data DPT (round(N_L / 4, -2) in a mimic design, N_L in a full-size one)."""
    d = design(name)
    if n_lineage is None or d.n_rule == "fixed":
        return d.n
    return quarter(n_lineage) if d.n_rule == "quarter" else int(n_lineage)


def root_shares(name: str | Design) -> tuple[float, float]:
    """(q_root, q_term) of ``sim.leadlag_root``: the root- and terminal-state cell shares of the design's
    lineage, which cut the pseudo-states at quantiles of the simulated tau."""
    L = LINEAGES[design(name).lineage]
    return L.q_root, L.q_term


# ----------------------------------------------------------------------------
# Cells of the global-test design and dataset blocks
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class M10Cell:
    """A cell of ``sim.leadlag_m10``.  ``name`` is stored and seeded; ``key_name`` is the name of the keys, which
    tables print.  ``targets``: 'ordering' (H0_null), 'late' (H0_late), 'select' (H0_select) or 'responder' (an
    M_del responder of one of its TFs at delay ``delta``).  ``R`` replicate datasets."""
    name: str
    key_name: str
    targets: str
    delta: float | None
    R: int

    @property
    def null(self) -> bool:
        return self.delta is None


M10_CELLS = (M10Cell("H0_null", "H0_null", "ordering", None, 1085), M10Cell("H0_late", "H0_late", "late", None, 1085),
             M10Cell("H0_select", "H0_select", "select", None, 1085),
             M10Cell("H1_002", "H1_0.02", "responder", 0.02, 200),
             M10Cell("H1_005", "H1_0.05", "responder", 0.05, 200),
             M10Cell("H1_010", "H1_0.10", "responder", 0.10, 200))


def m10_cell(name: str) -> M10Cell:
    """The cell of the global-test design with this stored name or name of the keys."""
    for c in M10_CELLS:
        if name in (c.name, c.key_name):
            return c
    raise KeyError(f"no cell {name!r} in the design m10")


@dataclass(frozen=True)
class Block:
    """Datasets with one record store: a design, or one cell of the global-test design (``cell`` its stored
    name, None elsewhere).  ``R`` datasets."""
    design: str
    cell: str | None
    R: int
    tier: int

    @property
    def label(self) -> str:
        """The label of the store: the dataset label without ``.rep<r>``."""
        return labels.cell_label(COMPONENT, self.design, self.cell)

    def dataset(self, r: int) -> str:
        """The dataset label of replicate ``r``."""
        return dataset_label(self.design, r, self.cell)

    def streams(self, r: int) -> "Streams":
        return Streams(self.dataset(r))


def blocks(tier: int | None = None, name: str | None = None) -> tuple[Block, ...]:
    """The dataset blocks in the order of ``DESIGNS`` (m10: its six cells); of one tier or one design."""
    out = []
    for d in designs(tier) if name is None else (design(name),):
        if tier not in (None, d.tier):
            continue
        if d.kind == "m10":
            out += [Block(d.name, c.name, c.R, d.tier) for c in M10_CELLS]
        else:
            out.append(Block(d.name, None, d.R, d.tier))
    return tuple(out)


def block(name: str | Design, cell: str | None = None) -> Block:
    """The block of a design, or of a cell of m10 (stored name or name of the keys)."""
    d = design(name)
    if d.kind == "m10":
        if cell is None:
            raise ValueError("the design m10 has one block per cell: name the cell")
        c = m10_cell(cell)
        return Block(d.name, c.name, c.R, d.tier)
    if cell is not None:
        raise ValueError(f"the cells of {d.name} share its datasets: a block has no cell")
    return Block(d.name, None, d.R, d.tier)


def n_datasets(tier: int | None = None, name: str | None = None) -> int:
    """Number of replicate datasets: the sum of R over the blocks."""
    return sum(b.R for b in blocks(tier, name))


# ----------------------------------------------------------------------------
# Focal cells and the pair layout of a replicate
# ----------------------------------------------------------------------------


def cell_id(mechanism: str, profile: str = "") -> str:
    """The id of a focal cell: ``profile=<p>,mechanism=<m>``, and ``mechanism=<m>`` without a profile (M_flat,
    or a mechanism over both profiles as the label of the profile contrast names it).  ``profile`` may be
    'pooled', the row of both profiles."""
    if mechanism not in MECHANISMS:
        raise ValueError(f"not a mechanism: {mechanism!r}")
    if not profile:
        return labels.cell_id([("mechanism", mechanism)])
    if profile not in PROFILES + (POOLED,) or mechanism == FLAT:
        raise ValueError(f"no cell of profile {profile!r} and mechanism {mechanism!r}")
    return labels.cell_id([("profile", profile), ("mechanism", mechanism)])


def pool_id(pool: str, profile: str = "", mechanism: str = "") -> str:
    """The id of a pooled cell of the rules: ``pool=delay0`` or ``pool=landmark``, a cell of the landmark pool
    ``pool=landmark,profile=pulse,mechanism=<m>``, or its reported row ``pool=landmark,profile=sigmoid``."""
    if pool not in ("delay0", "landmark"):
        raise ValueError(f"not a pool: {pool!r}")
    factors = [("pool", pool)]
    if profile:
        if pool != "landmark" or profile not in PROFILES:
            raise ValueError(f"no profile {profile!r} in the pool {pool!r}")
        factors.append(("profile", profile))
    if mechanism:
        if not profile or mechanism not in DELAY0:
            raise ValueError(f"no cell of mechanism {mechanism!r} in the pool {pool!r}")
        factors.append(("mechanism", mechanism))
    return labels.cell_id(factors)


@dataclass(frozen=True)
class Cell:
    """A focal cell of a design: a ``mechanism`` under a TF ``profile`` ('' for M_flat), with ``pairs`` focal
    pairs per dataset (P_f)."""
    profile: str
    mechanism: str
    pairs: int

    @property
    def id(self) -> str:
        return cell_id(self.mechanism, self.profile)


def _pairs_per_cell(kind: str) -> dict[str, int]:
    """P_f of each mechanism of a kind of design, M_flat last (sim.leadlag_core, _ofat, _mimic)."""
    if kind == "core":
        return {**{m: 4 for m in MECHANISMS[:-1]}, FLAT: 8}
    if kind == "ofat":
        return {"M_ident": 4, "M_aff": 4, "M_hill08": 4, "M_del005": 4, "M_unrel": 4, FLAT: 8}
    if kind in ("mimic", "fullmimic"):
        return {**{m: 8 for m in DELAY0}, "M_del002": 4, "M_del005": 4, "M_del010": 4, "M_kin005": 2, "M_unrel": 2,
                FLAT: 4}
    return {}


@lru_cache(maxsize=None)
def _cells(kind: str) -> tuple[Cell, ...]:
    per = _pairs_per_cell(kind)
    out = [Cell(p, m, per[m]) for p in PROFILES for m in MECHANISMS if m in per and m != FLAT]
    return tuple(out + ([Cell("", FLAT, per[FLAT])] if per else []))


def cells(name: str | Design) -> tuple[Cell, ...]:
    """The focal cells of a design in the order of the pair layout: profile, then mechanism, M_flat last (none
    in the global-test design)."""
    return _cells(design(name).kind)


def cell(name: str | Design, mechanism: str, profile: str = "") -> Cell:
    """The focal cell of a design with this mechanism and profile (KeyError when it has none)."""
    for c in cells(name):
        if (c.mechanism, c.profile) == (mechanism, profile):
            return c
    raise KeyError(f"no cell ({profile!r}, {mechanism!r}) in {design(name).name}")


def mechanisms(name: str | Design) -> tuple[str, ...]:
    """The mechanisms of a design, in the order of ``MECHANISMS``."""
    have = {c.mechanism for c in cells(name)}
    return tuple(m for m in MECHANISMS if m in have)


def n_pairs(name: str | Design) -> int:
    """Focal pairs per dataset: 88 (core), 48 (one-factor), 100 (mimic), 0 (m10).  Each pair has its own TF
    gene and target gene, so a dataset has twice as many focal genes (176, 96, 200)."""
    return sum(c.pairs for c in cells(name))


def set_index(name: str | Design, mechanism: str, r: int, slot: int) -> int:
    """The index j of the TF set and of the target set of pair ``slot`` of a mechanism in replicate ``r``.

    ``sim.leadlag_mechanisms``: (r P_f + i) mod 50.  ``sim.leadlag_mimic``: the four delay-0 mechanisms of a
    mimic design take (4 r P_f + k P_f + i) mod 50, k their position in ``DELAY0``, so that the 4 P_f = 32 TF
    sets of a profile are distinct within a replicate.
    """
    d = design(name)
    per = _pairs_per_cell(d.kind)
    if mechanism not in per:
        raise KeyError(f"{d.name} has no mechanism {mechanism!r}")
    P_f = per[mechanism]
    if not 0 <= slot < P_f:
        raise ValueError(f"{mechanism} has {P_f} pairs per cell in {d.name}: no slot {slot!r}")
    if d.kind in ("mimic", "fullmimic") and mechanism in DELAY0:
        return (4 * r * P_f + DELAY0.index(mechanism) * P_f + slot) % N_SETS
    return (r * P_f + slot) % N_SETS


@dataclass(frozen=True)
class Pair:
    """A focal pair of a replicate: its position ``index`` in the dataset's pair list, its ``mechanism`` and TF
    ``profile`` ('' for M_flat), its ``slot`` i within the cell, and the indices ``tf_set`` and ``target_set`` of
    its parameter sets in the pools of its profile and of its (profile, mechanism)."""
    index: int
    mechanism: str
    profile: str
    slot: int
    tf_set: int
    target_set: int

    @property
    def cell(self) -> str:
        return cell_id(self.mechanism, self.profile)

    @property
    def tf_gene(self) -> int:
        """Position of the pair's TF among the focal genes of the dataset: each pair has its own two genes, the
        TF at 2 x index and the target after it."""
        return 2 * self.index

    @property
    def target_gene(self) -> int:
        """Position of the pair's target among the focal genes of the dataset: 2 x index + 1."""
        return 2 * self.index + 1


def _replicate(d: Design, r, cell: str | None = None) -> int:
    R = block(d, cell).R
    if isinstance(r, bool) or not isinstance(r, Integral) or not 0 <= r < R:
        raise ValueError(f"{block(d, cell).label} has no replicate {r!r} (R = {R})")
    return int(r)


@lru_cache(maxsize=None)
def _layout(name: str, r: int) -> tuple[Pair, ...]:
    out = []
    for c in cells(name):
        for i in range(c.pairs):
            j = set_index(name, c.mechanism, r, i)
            out.append(Pair(len(out), c.mechanism, c.profile, i, j, j))
    return tuple(out)


def pairs(name: str | Design, r: int) -> tuple[Pair, ...]:
    """The focal pairs of replicate ``r`` of a design, in the order of the dataset (module docstring)."""
    d = design(name)
    if d.kind == "m10":
        raise ValueError("the design m10 has no focal pairs")
    return _layout(d.name, _replicate(d, r))


def members(name: str | Design, cell: str) -> tuple[int, ...]:
    """The pair indices of a focal or pooled cell, by design: the pairs of its mechanism and profile, and for a
    pool the delay-0 pairs.  A cell of the landmark pool also needs the estimated landmark class of the TF
    (:func:`needs_landmark`), and every cell that a rule reads the screen, both per replicate."""
    f = dict(labels.parse_cell_id(cell))
    if set(f) - {"pool", "profile", "mechanism"} or f.get("pool", "delay0") not in ("delay0", "landmark"):
        raise ValueError(f"not a focal or pooled cell: {cell!r}")
    out = []
    for p in _layout(design(name).name, 0):
        if "pool" in f and p.mechanism not in DELAY0:
            continue
        if "mechanism" in f and p.mechanism != f["mechanism"]:
            continue
        if f.get("profile", POOLED) != POOLED and p.profile != f["profile"]:
            continue
        out.append(p.index)
    return tuple(out)


def needs_landmark(cell: str) -> bool:
    """True for the landmark pool and its cells: membership also needs a landmark-class TF in the replicate."""
    return dict(labels.parse_cell_id(cell)).get("pool") == "landmark"


def delay0_pool(name: str | Design) -> tuple[int, ...]:
    """The pair indices of the delay-0 pool: M_ident, M_aff, M_hill02 and M_hill08, both profiles."""
    return members(name, POOL_DELAY0)


def veto_cells() -> tuple[str, ...]:
    """The ids of the 8 mechanism x profile cells of the delay-0 pool (``leadlag.m7_calls_rule`` (iii))."""
    return tuple(cell_id(m, p) for p in PROFILES for m in DELAY0)


def pulse_cells() -> tuple[str, ...]:
    """The ids of the 4 pulse-profile cells of the landmark pool (``leadlag.theta_s_rule`` (ii))."""
    return tuple(pool_id("landmark", "pulse", m) for m in DELAY0)


# ----------------------------------------------------------------------------
# Method rows (sim.leadlag_methods)
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Method:
    """A method row of a design.

    ``name`` as the keys write it; ``mode`` a pseudotime mode or ``TWO_GROUP``; ``B`` its draws per dataset (the
    largest number under sequential stopping; None for a procedure without draws of its own, such as the
    half-sample procedures); ``first``: it runs on the first ``first`` datasets (None: on every dataset);
    ``bandwidths``; ``mechanisms`` it is restricted to (empty: all); ``halves`` 'donor' or 'cell' for a
    half-sample procedure; ``references`` the reference laws of its interval, the primary one first; ``curves``
    'adjusted' and, on the placebo, also 'unadjusted'; ``variant`` '' for the main row of a method in a mode.
    """
    name: str
    mode: str
    B: int | None = None
    first: int | None = None
    bandwidths: tuple[float, ...] = (H,)
    mechanisms: tuple[str, ...] = ()
    halves: str = ""
    references: tuple[str, ...] = ()
    curves: tuple[str, ...] = CURVES
    variant: str = ""

    def runs(self, r: int) -> bool:
        """True where the row runs on replicate ``r``."""
        return self.first is None or r < self.first


@lru_cache(maxsize=None)
def _methods(name: str) -> tuple[Method, ...]:
    d = design(name)
    rows: list[Method] = []
    if d.kind == "core":                            # every method in the oracle and gene-split modes; the
        for mode in (m for m in d.modes if m != IN_SAMPLE):         # in-sample mode has point estimates only
            rows += [Method(m, mode, B_NULL) for m in CORE_METHODS]
        rows.append(Method("M3", ORACLE, B_NULL, bandwidths=(0.025, 0.10), mechanisms=(FLAT, "M_ident", "M_unrel"),
                           variant=SIZE_FORMULA))
    elif d.kind == "ofat":
        rows += [Method(m, GENE_SPLIT, B_NULL) for m in OFAT_METHODS]
    elif d.kind in ("mimic", "fullmimic"):
        cell_halves = d.n_halves("cell") > 0
        for mode in d.modes:
            rows += [Method("M7", mode, halves="donor", references=REFERENCES),
                     Method("M8", mode, halves="donor", references=REFERENCES[:1]),
                     Method("M9", mode, halves="donor", references=REFERENCES[:1])]
            if cell_halves:                         # the M7c arm
                rows.append(Method("M7c", mode, halves="cell", references=REFERENCES[:1]))
            if d.first:
                rows += [Method("M6", mode, B_NULL, first=d.first), Method("M3", mode, B_NULL, first=d.first)]
        if d.first:                                 # one two-group placebo per dataset
            rows += [Method("M3", TWO_GROUP, B_NULL, first=d.first, curves=BOTH_CURVES),
                     Method("M7", TWO_GROUP, first=d.first, halves="donor", references=REFERENCES,
                            curves=BOTH_CURVES)]
            if cell_halves:
                rows.append(Method("M7c", TWO_GROUP, first=d.first, halves="cell", references=REFERENCES[:1],
                                   curves=BOTH_CURVES))
    else:                                           # the global test
        for mode in d.modes:
            rows += [Method(m, mode, M10_B_MAX) for m in M10_TESTS]
            rows += [Method("M10u", mode, M10U_SETS), Method("pigeonhole", mode, M10_BOOT),
                     Method("targetboot", mode, M10_BOOT)]
    return tuple(rows)


def methods(name: str | Design, mode: str | None = None, r: int | None = None) -> tuple[Method, ...]:
    """The method rows of a design; of one mode and of the rows that run on replicate ``r`` where given.

    Core, oracle and gene-split modes: M1 (one-sided and two-sided), M2, M3, M4, M5 (IAAFT), M5z, M6, M11, M12
    and M13, B = 200 each; in the oracle mode M3 also at h = 0.025 and 0.10 for M_flat, M_ident and M_unrel
    (variant 'size_formula').  One-factor designs: M1, M3, M6.  Mimic designs: M7 with its comparator references,
    M8, M9 and, with cell halves, M7c; in the first 100 datasets M6 and M3, and M3 and M7 (M7c) on the two-group
    placebo with donor-adjusted and unadjusted curves.  Full-size mimic designs: M7, M8, M9.  Global test: M10,
    M10_TF and M10_pair (at most 1,999 permutations, stopped at 20 exceedances), M10u (200 sets) and the two
    intervals (B = 500).
    """
    rows = _methods(design(name).name)
    return tuple(x for x in rows if mode in (None, x.mode) and (r is None or x.runs(r)))


def method(name: str | Design, mode: str, method_name: str, variant: str = "") -> Method:
    """The one row of a design with this mode, method name and variant (KeyError when there is none)."""
    found = [x for x in methods(name, mode) if (x.name, x.variant) == (method_name, variant)]
    if len(found) != 1:
        raise KeyError(f"{len(found)} rows ({mode}, {method_name}, {variant!r}) in {design(name).name}")
    return found[0]


def estimates(name: str | Design, mode: str) -> tuple[str, ...]:
    """The point estimates of a design and mode that ``sim.leadlag_methods`` names: theta_P everywhere it
    names one ('theta_P point estimates only' in the in-sample mode of the core), theta_S, Delta_half and r_res
    with the methods that give their intervals or nulls (M6, M8, M9, M11, M12)."""
    d = design(name)
    if mode not in d.modes + ((TWO_GROUP,) if d.first else ()):
        raise KeyError(f"{d.name} has no mode {mode!r}")
    if d.kind == "m10":
        return ()
    if mode in (IN_SAMPLE, TWO_GROUP):
        return ("theta_P",)
    return {"core": ("theta_P", "theta_S", "Delta_half", "r_res"), "ofat": ("theta_P", "theta_S", "r_res")}.get(
        d.kind, ("theta_P", "theta_S", "Delta_half"))


# ----------------------------------------------------------------------------
# Rows that the rules read and classes (sim.replicate_policy)
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class RuleRow:
    """A cell that a C2 rule reads: register ``entry`` 4, 5 or 6; ``role`` 'named', 'veto' or 'reported' (a row
    of the pooled table that no rule reads); the ``design``, the ``cell`` (a cell id, or the stored name of a
    cell of m10), the ``method`` whose decisions are read, in the gene-split mode, and the ``R`` datasets."""
    entry: int
    role: str
    design: str
    cell: str
    method: str
    R: int

    @property
    def rule(self) -> str:
        return RULES[self.entry]


@lru_cache(maxsize=None)
def _rule_rows() -> tuple[RuleRow, ...]:
    mimic, full = design("mimic_B_plasma"), design("fullmimic_B_plasma")
    out = [RuleRow(4, "named", "m10", c.name, "M10", c.R) for c in M10_CELLS]
    out += [RuleRow(4, "veto", "m10", c.name, "M10", c.R) for c in M10_CELLS if c.null]
    out.append(RuleRow(5, "named", mimic.name, POOL_DELAY0, "M7", mimic.R))
    out += [RuleRow(5, "veto", mimic.name, c, "M7", mimic.R) for c in veto_cells()]
    out.append(RuleRow(5, "veto", full.name, POOL_DELAY0, "M7", full.R))
    out.append(RuleRow(6, "named", mimic.name, POOL_LANDMARK, "M8", mimic.R))
    out += [RuleRow(6, "veto", mimic.name, c, "M8", mimic.R) for c in pulse_cells()]
    out.append(RuleRow(6, "reported", mimic.name, LANDMARK_SIGMOID, "M8", mimic.R))
    return tuple(out)


def rule_rows(entry: int | None = None, role: str | None = None) -> tuple[RuleRow, ...]:
    """The cells that the C2 rules read (``sim.leadlag_switch_inputs``), of one entry and one role where given.

    Entry 4 (``leadlag.lambda_rule``): the six gene-split cells of m10, all named; its veto clause reads the
    three null cells.  Entry 5 (``leadlag.m7_calls_rule``): named, the pooled delay-0 cell of mimic_B_plasma;
    veto, its 8 mechanism x profile cells and the pooled delay-0 cell of fullmimic_B_plasma.  Entry 6
    (``leadlag.theta_s_rule``): named, the landmark pool of mimic_B_plasma; veto, its 4 pulse-profile cells;
    reported, the landmark pairs with a sigmoid design TF.
    """
    if entry is not None and entry not in RULES:
        raise KeyError(f"no C2 rule {entry!r}")
    return tuple(x for x in _rule_rows() if entry in (None, x.entry) and role in (None, x.role))


def row_class(name: str | Design, mode: str, method_name: str | None = None, cell: str | None = None,
              primary: bool = True) -> str:
    """The class D, X or P of a row of ``sim.replicate_policy``.

    Global test: D in the gene-split mode (the named cells of ``leadlag.lambda_rule``), P in the oracle mode.
    Elsewhere D for a named or veto row of entries 5 and 6: the gene-split mode, the method of the entry and its
    cell (None stands for any), in the primary analysis; ``primary=False`` marks a comparator reference, the
    placebo, unadjusted curves or another variant, which no rule reads.  Every other row is class X.
    """
    d = design(name)
    if mode not in d.modes + ((TWO_GROUP,) if d.first else ()):
        raise KeyError(f"{d.name} has no mode {mode!r}")
    if d.kind == "m10":
        return "D" if mode == GENE_SPLIT else "P"
    if primary and mode == GENE_SPLIT:
        for x in _rule_rows():
            if (x.design == d.name and x.role != "reported" and method_name in (None, x.method)
                    and cell in (None, x.cell)):
                return "D"
    return d.row_class


# ----------------------------------------------------------------------------
# Labels (sim.leadlag_streams, sim.streams)
# ----------------------------------------------------------------------------


def rep_width(name: str | Design) -> int:
    """Digits of the replicate index: 4 in the global-test design, 3 elsewhere."""
    return labels.rep_width(COMPONENT, design(name).name)


def cell_label(name: str | Design, cell: str | None = None) -> str:
    """``sim.leadlag.<design>[.<cell>]``: a design, a cell of m10 (stored name or name of the keys) or an
    analysis cell of a design, by its cell id (``sim.leadlag.core.profile=pulse,mechanism=M_ident``)."""
    d = design(name)
    if cell is None:
        return d.label
    if d.kind == "m10":
        return labels.cell_label(COMPONENT, d.name, m10_cell(cell).name)
    labels.parse_cell_id(cell)                      # an analysis cell is named by its factors
    return labels.cell_label(COMPONENT, d.name, cell)


def store_label(name: str | Design, cell: str | None = None) -> str:
    """The label of the record store of a design, or of a cell of m10."""
    return block(name, cell).label


def dataset_label(name: str | Design, r: int, cell: str | None = None) -> str:
    """The dataset label of replicate ``r``: ``sim.leadlag.<design>.rep<rrr>`` and, in the global-test design,
    ``sim.leadlag.m10.<cell>.rep<rrrr>``.  A replicate outside the design is refused."""
    b = block(name, cell)
    return labels.dataset_label(COMPONENT, b.design, b.cell, _replicate(design(name), r, cell), rep_width(name))


def timing_label(name: str | Design, r: int = 0, cell: str | None = None) -> str:
    """``sim.leadlag.<design>.timing<r>``: a timing-only dataset, never a replicate stream."""
    return labels.timing_label(store_label(name, cell), r)


def design_stream(name: str | Design, purpose: str) -> str:
    """A design-level stream: ``sim.leadlag.<design>.calib`` (the donor shift kappa), ``.genes`` (the ordering
    genes) or ``.focal`` (the focal TF and target pools).  A design that uses the sets of another design
    (``Design.params``) draws nothing on its own ``.genes`` and ``.focal`` labels."""
    if purpose not in DESIGN_STREAMS:
        raise ValueError(f"{purpose!r} is not one of {DESIGN_STREAMS}")
    return labels.sub(design(name).label, purpose)


def m10_stream(purpose: str) -> str:
    """A design-level stream of the global test: ``sim.leadlag.m10.graph``, ``.tf_pool``, ``.pool``, ``.late``
    or ``.responders``."""
    if purpose not in M10_STREAMS:
        raise ValueError(f"{purpose!r} is not one of {M10_STREAMS}")
    return labels.sub(design("m10").label, purpose)


@dataclass(frozen=True)
class Streams:
    """The stream labels of one dataset, ``dataset`` its label (:func:`dataset_label` or :func:`timing_label`).

    Every method returns ``<dataset>.<suffix>``.  The dataset label itself seeds the cells and the counts.
    """
    dataset: str

    def cells(self) -> str:
        """``.cells``: the draws of real cells of a mimic design."""
        return labels.sub(self.dataset, "cells")

    def halves(self, kind: str = "donor") -> str:
        """``.halves``: the donor half-samples; ``.cellhalves``: the cell half-samples (kind 'cell')."""
        return labels.sub(self.dataset, {"donor": "halves", "cell": "cellhalves"}[_kind(kind)])

    def half_root(self, kind: str, half: int) -> str:
        """``.half_root.<kind>.h<iii>``: the root jitter of the DPT of one half."""
        return labels.sub(self.dataset, "half_root", _kind(kind), app.half_token(half))

    def two_group(self, kind: str | None = None, half: int | None = None) -> str:
        """``.two_group``: the two-group placebo ordering of the dataset; with ``kind`` and ``half``,
        ``.two_group.<kind>.h<iii>``: the redraw of the order within each group in that half."""
        if kind is None and half is None:
            return labels.sub(self.dataset, "two_group")
        if kind is None or half is None:
            raise ValueError("a half is named by its kind and its id")
        return labels.sub(self.dataset, "two_group", _kind(kind), app.half_token(half))

    def two_group_expected(self) -> str:
        """``.two_group_expected``: the reorderings of the expected two-group curves."""
        return labels.sub(self.dataset, "two_group_expected")

    def method(self, name: str, two_group: bool = False) -> str:
        """The null and bootstrap draws of a method: ``.<method>`` with the name as the keys write it (M1, M2,
        M3, M4, M5, M5z, M6, M11, M12, M13), and ``.two_group.<method>`` for its run on the placebo; for the
        global test ``.perm.<method>`` (M10, M10_TF, M10_pair), ``.m10u``, ``.pigeonhole`` and ``.targetboot``.
        One label serves every pair, lag window, bandwidth and curve variant of the method on the dataset."""
        if name in M10_TESTS:
            tokens: tuple[str, ...] = ("perm", name)
        elif name in ("M10u", "pigeonhole", "targetboot"):
            tokens = (name.lower(),)
        elif name in DRAWING:
            return labels.sub(self.dataset, *(("two_group",) if two_group else ()), name)
        else:
            raise ValueError(f"the method {name!r} has no stream of its own")
        if two_group:
            raise ValueError(f"{name} does not run on the two-group placebo")
        return labels.sub(self.dataset, *tokens)

    def m10(self, suffix: str) -> str:
        """A per-replicate draw of the global test: ``.tfs`` (the TF sets), ``.reg`` (the regulator of each
        responder), ``.select`` (the candidates of H0_select), ``.match``, ``.decoy``, ``.m10u``, ``.pigeonhole``
        or ``.targetboot``."""
        if suffix not in M10_SUFFIXES:
            raise ValueError(f"{suffix!r} is not one of {M10_SUFFIXES}")
        return labels.sub(self.dataset, suffix)

    def perm(self, name: str) -> str:
        """``.perm.<method>``: the permutations of M10, M10_TF or M10_pair."""
        if name not in M10_TESTS:
            raise ValueError(f"{name!r} is not one of {M10_TESTS}")
        return labels.sub(self.dataset, "perm", name)


def _kind(kind: str) -> str:
    if kind not in KINDS:
        raise ValueError(f"a half is of kind {KINDS[0]!r} or {KINDS[1]!r}, not {kind!r}")
    return kind


def streams(name: str | Design, r: int, cell: str | None = None) -> Streams:
    """The stream labels of replicate ``r`` of a design (of a cell of m10)."""
    return Streams(dataset_label(name, r, cell))


def mcboot_label(name: str | Design, cell: str, *tokens) -> str:
    """The stream of the dataset bootstrap of a cell: ``sim.leadlag.<design>.<cell id>.mcboot[.<table>]``, and
    with a further token the contrast ``... .mcboot.<table>.<contrast>`` (``sim.leadlag_mc_ci``).  ``cell`` is a
    cell id (:func:`cell_id`, :func:`pool_id`) or a cell of m10."""
    return labels.mcboot_label(cell_label(name, cell), *tokens)


def contrast_label(name: str | Design, mechanism: str, table: str) -> str:
    """The stream of the profile contrast of a mechanism (``sim.leadlag_core``):
    ``sim.leadlag.<design>.mechanism=<m>.mcboot.<table>.profile_diff``."""
    return mcboot_label(name, cell_id(mechanism), table, PROFILE_DIFF)


# table token of the Monte Carlo intervals of each design: the file stem without 'sim_leadlag_'
TABLE = {d.name: ("tier2" if d.tier == 2 else {"fullmimic": "mimic"}.get(d.kind, d.kind)) for d in designs()}
