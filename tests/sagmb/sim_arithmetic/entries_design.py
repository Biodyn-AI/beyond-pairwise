"""Design values computed from the committed design tables (data/sagmb/tables, the S1 values of the keys) (exact).

* C3 cells (motifs.cells): the in-cap cells of the eligible blocks of the regime-eligible states (10x 3'), immune and
  lung; the subsample of the stated n (20,000) by largest remainder over the blocks (ties in the string order of
  block_id); its block sizes, its donor shares (Kish effective number, largest share) and those of all in-cap cells,
  with the count of in-cap cells that the same clause restates; the within-regime n of three states; the nested
  subsample of the stated n (60,000), whose n_b do not exceed N_b in any block.
* C3 network objects: |U| and |T| of each dataset's universe U and |C| = |T| (|U| - 1) - |T| (|T| - 1) / 2
  (motifs.objects); K = floor(kappa |T| + 1/2) at the kappa grid (motifs.budget); k_ct = the number of states with >= 1%
  of the C3 cells (the subsample's n_b in immune, the in-cap cells in lung) and the smallest and largest immune state
  share, x 100 and exact (motifs.k_choice); the immune E_ref base rate in C (n_pairs of the E_ref row of
  design_edge_sets.csv at the universe threshold of motifs.objects, which the key calls the directed (TF, target)
  pairs of E_ref; the table holds one count, so only the count is compared) and the expected reference pairs among the
  K pairs at the primary kappa (motifs.precision); the C3 application-like scale of sim.design_inputs: |U|, |T| and
  the donors of the immune U row (its donors with an eligible 10x 3' block in the analysis states, which the key
  states as '20 donors with an eligible 3' block in the analysis states, the n_donors of the U row; S1 values of
  design_universe').
* C3 design inputs (sim.motifs_real_design_inputs): the TF and non-TF counts of the immune universe U and the
  ceil(0.1 |T_U|) TFs of s_hub; L_c and sigma_c = ln(q75 / q25) / 1.349 per state (design_libraries.csv); arm A's donor
  x state counts, the subsample's counts rescaled to the stated 4,000 by largest remainder over the groups (ties by
  donor, then state), with their donors, groups, Kish number and state counts, and the subsample's state shares; the
  share-weighted geometric mean of L_c and root mean square of sigma_c.
* motifs.jackknife: D, D_Kish of the C3 cells, df = floor(D_Kish) - 1 and t_(df, 0.975), and the donors of lung; the
  D_Kish of the arm-A donor shares that motifs.label_oc_rule quotes.
* sim.motifs_tier1: arm A's |T| = round(2,200 |T_U| / |U|), |H|, the ratios and every copy of the immune |T_U| and
  |U| that it prints (design_universe.csv), K at kappa = 10 and 2.5 (half up), the top-K densities over
  |C| = |T| (p - 1) - |T| (|T| - 1) / 2 and the application's at kappa = 10; the dataset counts of arm M; the donors,
  states and k_ct of the arm-A composition (iv) that it quotes.  sim.motifs_metrics: the datasets of its pooled
  closure rows and of its S2 and arm-A rows (the R of sim.motifs_tier1 summed over the cells each row names) and K at
  kappa = 2.5.
* The arm-A programs that register entry 7's named cells, sim.motifs_tier1 and motifs.label_oc_rule state: k0 =
  C - 1 + k_extra (sim.motifs_generator; C = the immune analysis states of design_universe.csv, k_extra = 20 in A2
  and 0 elsewhere, as the generator states them), the C - 1 type dimensions of A2 and the k_ct of an A1 dataset
  (the simulation clause of motifs.k_choice, the cell types with >= 1% of the dataset's cells, on the arm-A state
  counts of (iv)), the clause that also gives the k_ct of sim.motifs_tier1.
* sim.motifs_generator: the arm-M type counts at n = 2,000, k0 + 1 types with shares proportional to 0.6^c (0.6 as
  printed, exact), by largest remainder (ties by type); the arc counts 15|T| and 1.5|T| at the |T| it names
  (unrounded: the comparison rule rounds 1.5 x 163 = 244.5 half up) and the arm-A |T| it names (that of
  sim.motifs_tier1, from design_universe.csv); its rounding clause ('each arc count rounded half up (1.5 x 163 = 244.5
  gives 245)'): the factor, the product, its rounding half up and the |T|; the immune analysis states
  (design_universe.csv) and the arm-A donors that it names.
* sim.cond_generator: S = the median over the immune analysis states of the state median lib_decontx_nondom;
  sim.cond_s1: the largest and the smallest of these state medians, at the states it names; cond.eligibility: the
  lung donors (n_donors of the lung U row).
* sim.assoc_structure: the donor weights of the in-cap cells of the analysis states (Kish number, largest weight).
* shared.mc_interval: the donor clusters of the C1 run split at the S1 values (the blocks of cond.placebo_run_split:
  the C3 blocks with >= 2 10X runs that hold >= 50 in-cap cells each, design_runs.csv, both numbers read from the
  rule), the donors of the immune pool and the fewest and the most per state.
* The C2 lineages (design_lineages.csv) that register entries 5 and 6 and the M7 reference quote: the lineage cells,
  donors, Kish donors and the M7 df = D_Kish - 1 (leadlag.m7, sim.leadlag_inputs); the donor-rule outcome (the donors
  that pass leadlag.donor_rule of all donors, with the stated pass or M7c checked) of the precondition of entry 5 and
  as sim.leadlag_mimic and shared.s1_reference_run restate it; rho_lib = B_plasma's libsize_placebo_spearman
  (sim.leadlag_inputs, sim.leadlag_ofat) and the ends of sim.leadlag_ofat's compositional trend (the
  nonlibrary_fraction_median of B cell and of plasma cell, immune 3p rows of design_libraries.csv); sim.leadlag_mimic's
  cells n = round(N_L/4, -2) (half up) with N_L and D_L, the n = N_L of fullmimic_B_plasma and the B_plasma gap
  statistic (flagged).

Every largest remainder is computed in exact rational arithmetic, so that equal remainders tie exactly and the order
the key states decides them: 'the string order of block_id, compared by code point, not in the numeric order of the
donor number' (motifs.cells; the row order of design_blocks.csv) and donor id, then state
(sim.motifs_real_design_inputs (iv)), each in the code-point order of the strings as design_blocks.csv writes them
('TSP10|...' before 'TSP2|...').

The committed tables are read through ``sagmb.data.pinning.pinned_path`` once data/sagmb/tables/sim_design_inputs.csv
exists (the pinning step writes it before F1): a table that it does not list, or whose SHA-256 or rows differ from
its row, is refused, and so is a table whose bytes change between that check and the read (the bytes parsed are
hashed and compared with the row); a refused table makes every figure that reads it an 'error'.  Before that table
exists they are read directly from ``sagmb.common.TABLES``, without a hash check.  So the figures run in both states,
and each record says which read ran: a figure that reads a design table declares ``pinned_inputs`` exactly when
sim_design_inputs.csv exists at its registration (:func:`_fig`; a figure computed from the key texts alone never
does), and its reads are made in that state only: every registration reads the tables afresh (:func:`register`
clears the cached reads), a cached read serves only the state of the pin table in which it was made (:func:`_cached`),
and a recomputation in the other state (the pin table written or removed since the registration) raises, so that
the figure is an 'error' until the module is registered again (one that declares ``pinned_inputs`` is 'not run'
while the table does not exist, as the harness then does not recompute it).  A figure that reads a table while
registered as computed from the texts alone, or none while registered as reading them, is an 'error' too.  The
report's ``pinned_table`` gives the SHA-256 of sim_design_inputs.csv when the report is written (None while it does
not exist).  :func:`inputs` returns how each table was read and the SHA-256 of the bytes parsed; no harness field
records it.  The design constants that the keys state (the subsample n, the arm-A n, the sigma divisor, the base of
the arm-M type shares, k_extra, the 1% of k_ct, from the application clause of motifs.k_choice for the C3 cells and
from its simulation clause for an arm-A dataset, the run-split minima) are read from the texts.
"""
from __future__ import annotations

import hashlib
import io
import math
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache, wraps

import numpy as np
import pandas as pd
from scipy import stats

from sagmb import common
from sagmb.data import pinning
from sagmb.sim import intervals as I
from sim_arithmetic import harness as H

INPUTS = "sim.motifs_real_design_inputs"
CELLS = "motifs.cells"
OBJECTS = "motifs.objects"
K_BUDGET = "motifs.budget"
K_CHOICE = "motifs.k_choice"
PRECISION = "motifs.precision"
DESIGN_INPUTS = "sim.design_inputs"
ELIGIBILITY = "cond.eligibility"
S1_RUN = "shared.s1_reference_run"
JACKKNIFE = "motifs.jackknife"
LABEL_OC = "motifs.label_oc_rule"
TIER1 = "sim.motifs_tier1"
METRICS = "sim.motifs_metrics"
GENERATOR = "sim.motifs_generator"
COND_GEN = "sim.cond_generator"
COND_S1 = "sim.cond_s1"
ASSOC = "sim.assoc_structure"
M7 = "leadlag.m7"
LEADLAG_INPUTS = "sim.leadlag_inputs"
LEADLAG_OFAT = "sim.leadlag_ofat"
LEADLAG_MIMIC = "sim.leadlag_mimic"
MC_INTERVAL = "shared.mc_interval"
RUN_SPLIT = "cond.placebo_run_split"
LINEAGES = ("B_plasma", "mono_macro", "AT2_AT1")

# anchors of the design constants read from the texts
SUBSAMPLE_N = "immune = a block-stratified subsample of n = 20,000 of the in-cap cells"
WITHIN_N = "n = min(20,000, the state's in-cap cells of eligible blocks)"
ARM_A_N = "rescaled to n = 4,000 by largest remainder over the donor x state groups"
SIGMA = "sigma_c = ln(q75_c / q25_c) / 1.349"
NESTED = "immune n = 60,000 (the full-sample sensitivity; n_b <= N_b in every block at the S1 values)"
DETECTION = "the Lambert TFs (shared.tf_list) in the dataset's U (shared.universe_detection 0.10)"
KAPPAS = "kappa in {2.5, 5, 10, 20, 40}"
K_CT = "the number of states of shared.state_definition with >= 1% of the dataset's C3 cells"   # application
SIM_K_CT = "in simulation the number of cell types with >= 1% of the dataset's cells"           # simulated datasets
PRIMARY_KAPPA = "primary kappa = 10, secondary"
# the cells of sim.motifs_tier1 (their R is the last number of each anchor)
TIER1_A = {"A1": ("A1: H_0^prog, k0 = 9, R = 120", -1), "A2": ("k_ct < k0), R = 30", -1),
           "A3": ("phi = 0, R = 50", -1), "A4": ("phi = 1.0, R = 40 (240 datasets)", 1)}
ARM_M = ("R = 100 in the 6 null cells (none = H_0^prog, phi = 0 = H_0^FFL) and R = 50 in the 9 alternative cells "
         "(1,050 datasets)")
ARM_M_GRID = "k0 in {0, 3, 8} x regulation in {none, phi = 0, 0.25, 0.5, 1.0}"
CLO = "O1, n = 2,000, k0 = 3, phi in {0, 1.0}, R = 50"
S2_REPS = "S2 with N4^W on A1 reps 0-39"
DIMS = ("p = 2,200 with |T| = round(2,200 x 785 / 10,590) = 163 and |H| = 2,037, so that |T|/p = 0.0741 equals the "
        "immune ratio 785 / 10,590 (S1 values of design_universe.csv) and n/p = 1.82 is close to the immune 20,000 / "
        "10,590 = 1.89")
K_EXTRA = "(arm A2: k_extra = 20; elsewhere 0)"                 # sim.motifs_generator: [20, 0]
# the run split: its rule (cond.placebo_run_split) and the donor clusters that shared.mc_interval quotes
RUN_SPLIT_RULE = "label blocks of the analysis states with >= 2 10X runs that hold >= 50 in-cap cells each"
RUN_SPLIT_DONORS = ("(cond.placebo_run_split; 17 donors in the immune pool, 5-15 per state at S1, factors 0.855 to "
                    "0.498)")


# ----------------------------------------------------------------------------- tables
_READ: dict[str, dict] = {}              # table name -> how it was read since the caches were cleared (inputs())
_USES = [0]                              # calls of table(), subsample() and arm_a(), cached or not (_fig)
_STATE: list = [None]                    # whether sim_design_inputs.csv existed when the cached results were read


def _cached(f):
    """``f`` cached (``lru_cache``), with every call, cached or not, counted in ``_USES``: what a figure reads of the
    tables, directly or through a cached result (:func:`_fig`).  A cached result serves only the state of
    sim_design_inputs.csv in which it was read: a call in the other state (the table written or removed since) clears
    every cache first (:func:`clear_caches`), so that a direct read is never served for a pinned one, nor the
    reverse."""
    cached = lru_cache(maxsize=None)(f)

    @wraps(f)
    def call(*args):
        _USES[0] += 1
        state = pinning.table_path().exists()
        if _STATE[0] != state:
            clear_caches()
            _STATE[0] = state
        return cached(*args)
    call.cache_clear = cached.cache_clear
    return call


@_cached
def table(name: str) -> pd.DataFrame:
    """A committed design table, parsed from the bytes that it hashes: through ``pinning.pinned_path`` once
    sim_design_inputs.csv exists (refused when unlisted, changed, or replaced while it is read), else directly from
    ``common.TABLES``."""
    key = f"{{TABLES}}/{name}"
    pinned = pinning.table_path().exists()
    path = pinning.pinned_path(key) if pinned else common.TABLES / name
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if pinned:
        listed = pinning.read_table().set_index("path").loc[key, "sha256"]
        if sha != listed:
            raise pinning.PinMismatch(f"{key}: sha256 {sha[:12]} != pinned {listed[:12]} ({pinning.TABLE_NAME}); "
                                      "the table changed while it was read")
    _READ[name] = {"path": key, "read": "pinned" if pinned else "direct", "sha256": sha}
    return pd.read_csv(io.BytesIO(raw))


def inputs() -> dict:
    """The design tables that this module has read since its caches were last cleared (:func:`clear_caches`: at a
    registration, or at a call in another state of the pin table) and how (for a caller; no harness field records
    it): ``design_tables`` ('pinned' through ``pinning.pinned_path``, 'direct' from ``common.TABLES``, 'mixed', or
    'none' before any read), the pin table and its SHA-256 when it exists, and per table its listed path, how it was
    read and the SHA-256 of the bytes parsed."""
    modes = {r["read"] for r in _READ.values()}
    pin = pinning.table_path()
    return {"design_tables": modes.pop() if len(modes) == 1 else "mixed" if modes else "none",
            "pin_table": f"{{TABLES}}/{pinning.TABLE_NAME}" if pin.exists() else None,
            "pin_table_sha256": common.sha256_file(pin) if pin.exists() else None,
            "files": {k: dict(v) for k, v in sorted(_READ.items())}}


def clear_caches() -> None:
    """Forget the tables read and everything cached from them.  :func:`register` calls it first, so that every
    registration reads the tables afresh (a caller that moves ``common.TABLES``, or writes or removes the pin table,
    within one process registers the module again, and the figures then declare ``pinned_inputs`` by the new state);
    a cached call in another state of the pin table than that of the cached results calls it too (:func:`_cached`)."""
    for f in (table, subsample, arm_a):
        f.cache_clear()
    _READ.clear()
    _STATE[0] = None


def largest_remainder(weights, total: int) -> np.ndarray:
    """Integer counts summing to ``total`` proportional to ``weights``, in exact rational arithmetic (integers and
    Fractions exact, a float at its binary value): the remainder goes to the largest fractional parts, ties in the
    order of the weights."""
    w = [Fraction(x) for x in np.asarray(weights).tolist()]
    s = sum(w)
    q = [x * total / s for x in w]
    f = [math.floor(x) for x in q]
    order = sorted(range(len(q)), key=lambda i: (-(q[i] - f[i]), i))
    for i in order[:total - sum(f)]:
        f[i] += 1
    return np.array(f, dtype=int)


def c3_blocks(dataset: str) -> pd.DataFrame:
    """The eligible 10x 3' blocks of the dataset's regime-eligible states, in the string order of block_id, compared
    by code point (the order in which motifs.cells breaks the ties of its largest remainder)."""
    b = table("design_blocks.csv")
    b = b[(b.dataset == dataset) & (b.stratum == "3p") & b.eligible & b.regime_eligible]
    return b.sort_values("block_id").reset_index(drop=True)


@_cached
def subsample(n: int) -> pd.DataFrame:
    b = c3_blocks("immune").copy()
    b["n_b"] = largest_remainder(b.n_in_cap.to_numpy(), n)
    return b


def kish(counts) -> tuple[float, float]:
    w = np.asarray(counts, dtype=float)
    w = w / w.sum()
    return float(1 / np.sum(w ** 2)), float(w.max())


@_cached
def arm_a(n_sub: int, n_arm: int) -> pd.DataFrame:
    g = subsample(n_sub).groupby(["donor", "state"]).n_b.sum().reset_index().sort_values(["donor", "state"])
    g = g.reset_index(drop=True)
    g["nA"] = largest_remainder(g.n_b.to_numpy(), n_arm)
    return g


def state_shares(n_sub: int) -> pd.Series:
    s = subsample(n_sub).groupby("state").n_b.sum()
    return (s / s.sum()).sort_values(ascending=False)


def library_rows() -> pd.DataFrame:
    """The immune 3p rows of the regime-eligible (analysis) states of design_libraries.csv."""
    L = table("design_libraries.csv")
    return L[(L.dataset == "immune") & (L.stratum == "3p") & L.regime_eligible].set_index("state")


def libraries(divisor: float) -> pd.DataFrame:
    L = library_rows()
    return L.assign(sigma=np.log(L.lib_decontx_nondom_q75 / L.lib_decontx_nondom_q25) / divisor)


def library_row(dataset: str, stratum: str, state: str) -> pd.Series:
    """The one row of design_libraries.csv of a dataset, stratum and state."""
    L = table("design_libraries.csv")
    r = L[(L.dataset == dataset) & (L.stratum == stratum) & (L.state == state)]
    if len(r) != 1:
        raise ValueError(f"design_libraries.csv has {len(r)} rows of {dataset} {stratum} {state}")
    return r.iloc[0]


def universe_row(dataset: str = "immune") -> pd.Series:
    """The one U row (the union of the analysis states) of the dataset in design_universe.csv."""
    u = table("design_universe.csv")
    r = u[(u.dataset == dataset) & u.state.str.startswith("U (")]
    if len(r) != 1:
        raise ValueError(f"design_universe.csv has {len(r)} U rows of {dataset}")
    return r.iloc[0]


def universe(dataset: str = "immune") -> tuple[int, int]:
    """(|U|, |T|) of the dataset's universe U at the 10% detection threshold."""
    r = universe_row(dataset)
    return int(r.n_genes_10pct), int(r.n_tfs_10pct)


def universe_donors(dataset: str = "immune") -> int:
    """n_donors of the dataset's U row: its donors with an eligible 10x 3' block in the analysis states (the
    marginals stage counts the donors of the eligible blocks only; a donor whose 3' cells of these states lie in
    blocks below the eligibility minimum is not one of them)."""
    return int(universe_row(dataset).n_donors)


def analysis_states(dataset: str = "immune") -> int:
    """The number of the dataset's analysis states (its rows of design_universe.csv with analysis_state)."""
    u = table("design_universe.csv")
    return int(u[u.dataset == dataset].analysis_state.eq(True).sum())


def type_dimensions() -> int:
    """C - 1, the type dimensions of an arm-A dataset (sim.motifs_generator: mu_c = 2 e_c for c < C, mu_C = 0), C =
    the immune analysis states."""
    return analysis_states() - 1


def half_up(x) -> int:
    return math.floor(Fraction(x) + Fraction(1, 2))


def candidates(t: int, p: int) -> int:
    """|C| = |T| (p - 1) - |T| (|T| - 1) / 2: the TF-gene pairs of a TF set T among p genes."""
    return t * (p - 1) - t * (t - 1) // 2


def e_ref_pairs(dataset: str, threshold) -> int:
    """n_pairs of the one E_ref row of design_edge_sets.csv at a universe threshold."""
    e = table("design_edge_sets.csv")
    r = e[(e.dataset == dataset) & (e.edge_set == "E_ref") & np.isclose(e.universe_threshold, float(threshold))]
    if len(r) != 1:
        raise ValueError(f"design_edge_sets.csv has {len(r)} E_ref rows of {dataset} at universe threshold {threshold}")
    return int(r.n_pairs.iloc[0])


def state_key(name: str) -> str:
    """A state as the keys write it in lists ('CD8-positive alpha-beta T cell') -> the table's name."""
    return {s.replace(",", ""): s for s in library_rows().index}[name]


def lineage(name: str) -> pd.Series:
    d = table("design_lineages.csv")
    return d[d.lineage == name].iloc[0]


def n_l(name: str) -> int:
    """N_L of a lineage, its cells with a finite full-data DPT (sim.leadlag_inputs, sim.leadlag_mimic): n_cells of
    design_lineages.csv counts every lineage cell, of which the full-data ordering leaves the n_lib_O_excluded cells
    out (lib_O <= 0) and orders the n_nonfinite cells with an infinite DPT, so N_L = n_cells - n_lib_O_excluded -
    n_nonfinite (``entries_s1.finite_dpt_cells`` reads this count)."""
    row = lineage(name)
    return int(row.n_cells) - int(row.n_lib_O_excluded) - int(row.n_nonfinite)


def donor_rule_outcome(name: str, passes: bool) -> int:
    """n_donors_rule of a lineage (its donors that pass leadlag.donor_rule) when its donor_rule_pass is the outcome
    the key states (``passes``: evaluated; else under M7c), -1 when it is not."""
    row = lineage(name)
    return int(row.n_donors_rule) if bool(row.donor_rule_pass) == passes else -1


# ----------------------------------------------------------------------------- the design constants of the texts
def n_sub(ctx) -> int:
    return int(ctx.numbers(CELLS, None, SUBSAMPLE_N)[0])


def sub(ctx) -> pd.DataFrame:
    return subsample(n_sub(ctx))


def c3_state_cells(ctx, dataset: str) -> pd.Series:
    """The C3 cells per state (motifs.cells): the subsample's n_b in immune, all in-cap cells of the eligible blocks in
    lung."""
    if dataset == "immune":
        return sub(ctx).groupby("state").n_b.sum()
    return c3_blocks(dataset).groupby("state").n_in_cap.sum()


def arm(ctx) -> pd.DataFrame:
    return arm_a(n_sub(ctx), int(ctx.numbers(INPUTS, None, ARM_A_N)[0]))


def libs(ctx) -> pd.DataFrame:
    return libraries(float(ctx.numbers(INPUTS, None, SIGMA)[0]))


def tier1_r(ctx, cell: str) -> int:
    anchor, i = TIER1_A[cell]
    return int(ctx.numbers(TIER1, None, anchor)[i])


def arm_a_count(ctx, by: str) -> int:
    """The donors (``by='donor'``) or states with arm-A cells (sim.motifs_real_design_inputs (iv))."""
    return int((arm(ctx).groupby(by).nA.sum() > 0).sum())


def k_ct_of(ctx, cells: pd.Series, anchor: str = K_CT) -> int:
    """k_ct (motifs.k_choice): the number of groups with >= 1% (as the key prints it) of the cells per group.  The 1%
    is read from the clause ``anchor`` of motifs.k_choice: its application clause (``K_CT``, the default) for the C3
    cells per state of an application dataset, its simulation clause (``SIM_K_CT``) for the cells per cell type of a
    simulated dataset (arm A: the immune analysis states, with the counts of sim.motifs_real_design_inputs (iv))."""
    least = I.as_fraction(ctx.numbers(K_CHOICE, None, anchor)[0]) / 100
    return sum(Fraction(int(c), int(cells.sum())) >= least for c in cells)


def arm_a_k0(ctx, cell: str) -> int:
    """k0 = C - 1 + k_extra of an arm-A cell (sim.motifs_generator): the type dimensions of the immune analysis
    states and k_extra as the generator states it (20 in A2, 0 elsewhere)."""
    a2, elsewhere = (int(v) for v in ctx.numbers(GENERATOR, None, K_EXTRA))
    return type_dimensions() + (a2 if cell == "A2" else elsewhere)


def run_split_blocks(ctx) -> pd.DataFrame:
    """The blocks of the immune run split (cond.placebo_run_split) at the S1 values: the C3 blocks (the eligible
    immune 10x 3' blocks of the analysis states) with >= 2 10X runs that hold >= 50 in-cap cells each (design_runs.csv;
    the two numbers read from the rule)."""
    runs, cells = (int(v) for v in ctx.numbers(RUN_SPLIT, None, RUN_SPLIT_RULE))        # [2, 50]
    b = c3_blocks("immune")
    r = table("design_runs.csv")
    held = r[r.block_id.isin(set(b.block_id)) & (r.n_in_cap >= cells)].groupby("block_id").size()
    return b[b.block_id.isin(held.index[held >= runs])]


# ----------------------------------------------------------------------------- registration
def register(reg):
    clear_caches()          # every registration reads the tables afresh, by the state that its figures declare
    _cells(reg)
    _c3_objects(reg)
    _inputs(reg)
    _jackknife_tier1(reg)
    _programs(reg)
    _metrics(reg)
    _others(reg)
    _run_split(reg)
    _lineages(reg)


def _fig(reg, fid, key, anchor, printed, recompute, kind="exact", tables=True, **kw):
    """Register one figure.  ``tables``: its recomputation reads the committed design tables (:func:`table`, also
    through :func:`subsample` and :func:`arm_a`); such a figure declares ``pinned_inputs`` exactly when
    sim_design_inputs.csv exists at registration, as :func:`table` then reads through ``pinning.pinned_path``.  False
    for a figure computed from the key texts alone.  A recomputation that reads otherwise raises (verdict 'error'), and
    so does a recomputation of a figure that reads the tables in another state of the pin table than at its
    registration (the table written or removed since; checked before and after the recomputation), so that no
    declaration is wrong: its reads are made in the state it declares, a cached one included (:func:`_cached`)."""
    pinned = tables and pinning.table_path().exists()

    def same_state():
        if tables and pinning.table_path().exists() != pinned:
            raise ValueError(f"{pinning.TABLE_NAME} was {'removed' if pinned else 'written'} after the registration; "
                             "register the module again")

    def checked(ctx):
        same_state()
        before = _USES[0]
        out = recompute(ctx)
        same_state()                     # nor while the figure was recomputed
        read = _USES[0] > before
        if read != tables:
            raise ValueError(f"the recomputation reads {'a' if read else 'no'} committed design table, but the figure "
                             f"is registered with tables={tables}")
        return out
    reg.figure(fid, key=key, anchor=anchor, printed=printed, kind=kind, recompute=checked, pinned_inputs=pinned, **kw)


def _cells(reg):
    a = "(S1 values of design_blocks.csv: 160,090 cells in 529 blocks of 10 states and 20 donors)"

    def imm():
        return c3_blocks("immune")
    _fig(reg, "design.cells.immune.cells", CELLS, a, "160,090", lambda ctx: int(imm().n_in_cap.sum()))
    _fig(reg, "design.cells.immune.blocks", CELLS, a, "529", lambda ctx: len(imm()))
    _fig(reg, "design.cells.immune.states", CELLS, a, "10", lambda ctx: imm().state.nunique())
    _fig(reg, "design.cells.immune.donors", CELLS, a, "20", lambda ctx: imm().donor.nunique())
    nb = "(the extract's seeded per-block rank, so no new stream is drawn and the subsample is nested in in_cap; S1 " \
         "values: n_b from 6 to 63, median 37; 475 blocks with n_b >= 10 holding 19,571 cells;"
    _fig(reg, "design.cells.n_b_range", CELLS, nb, ("6", "63"),
         lambda ctx: (int(sub(ctx).n_b.min()), int(sub(ctx).n_b.max())), kind="range")
    _fig(reg, "design.cells.n_b_median", CELLS, nb, "37", lambda ctx: float(sub(ctx).n_b.median()))

    def ge(ctx):
        return sub(ctx)[sub(ctx).n_b >= int(ctx.numbers(CELLS, None, nb)[4])]      # [6, 63, 37, 475, 10, 19,571]
    _fig(reg, "design.cells.blocks_ge10", CELLS, nb, "475", lambda ctx: len(ge(ctx)))
    _fig(reg, "design.cells.cells_ge10", CELLS, nb, "19,571", lambda ctx: int(ge(ctx).n_b.sum()))
    sh = ("donor shares of the subsample with Kish effective number 8.55 and largest share 0.174; the 160,090 in-cap "
          "cells give 8.56 and 0.173)")

    def sub_kish(ctx):
        return kish(sub(ctx).groupby("donor").n_b.sum())

    def cap_kish():
        return kish(imm().groupby("donor").n_in_cap.sum())
    _fig(reg, "design.cells.kish_subsample", CELLS, sh, "8.55", lambda ctx: sub_kish(ctx)[0])
    _fig(reg, "design.cells.share_subsample", CELLS, sh, "0.174", lambda ctx: sub_kish(ctx)[1])
    _fig(reg, "design.cells.in_cap_total", CELLS, sh, "160,090", lambda ctx: int(imm().n_in_cap.sum()),
         note="the count of the in-cap cells, restated with their donor shares")
    _fig(reg, "design.cells.kish_in_cap", CELLS, sh, "8.56", lambda ctx: cap_kish()[0])
    _fig(reg, "design.cells.share_in_cap", CELLS, sh, "0.173", lambda ctx: cap_kish()[1])
    lung = "(S1 values: 10,947 cells in 32 blocks of 8 states and 4 donors)"

    def lb():
        return c3_blocks("lung")
    _fig(reg, "design.cells.lung.cells", CELLS, lung, "10,947", lambda ctx: int(lb().n_in_cap.sum()))
    _fig(reg, "design.cells.lung.blocks", CELLS, lung, "32", lambda ctx: len(lb()))
    _fig(reg, "design.cells.lung.states", CELLS, lung, "8", lambda ctx: lb().state.nunique())
    _fig(reg, "design.cells.lung.donors", CELLS, lung, "4", lambda ctx: lb().donor.nunique())
    within = "(S1 values 18,996, 20,000 and 20,000; the within-regime networks)"
    for i, (state, p) in enumerate((("B cell", "18,996"), ("CD4-positive, alpha-beta T cell", "20,000"),
                                    ("macrophage", "20,000"))):
        anchor = within if i == 0 else ("18,996, 20,000 and" if i == 1 else "and 20,000; the within-regime networks)")
        _fig(reg, f"design.cells.within_regime.{i}", CELLS, anchor, p,
             lambda ctx, s=state: min(int(ctx.numbers(CELLS, None, WITHIN_N)[0]),
                                      int(imm()[imm().state == s].n_in_cap.sum())))

    def nested(ctx):
        """The stated n when its subsample by the same rule has n_b <= N_b in every block, else -1."""
        n = int(ctx.numbers(CELLS, None, NESTED)[0])
        cap = imm().n_in_cap.to_numpy()
        return n if bool((largest_remainder(cap, n) <= cap).all()) else -1
    _fig(reg, "design.cells.nested_60000", CELLS, NESTED, "60,000", nested,
         note="the stated n if n_b <= N_b in every block of its subsample, else -1")


def _c3_objects(reg):
    """The network objects of the S1 tables that motifs.objects, motifs.budget, motifs.k_choice and motifs.precision
    state, and the C3 application-like scale that sim.design_inputs quotes."""
    ut = "(S1 values of design_universe.csv: immune |U| = 10,590 and |T| = 785; lung 12,407 and 980)"
    cs = "(immune 8,004,645; lung 11,678,170)"
    for ds, (u, t), c in (("immune", ("10,590", "785"), "8,004,645"), ("lung", ("12,407", "980"), "11,678,170")):
        _fig(reg, f"design.objects.{ds}.U", OBJECTS, ut, u, lambda ctx, d=ds: universe(d)[0])
        _fig(reg, f"design.objects.{ds}.T", OBJECTS, ut, t, lambda ctx, d=ds: universe(d)[1])
        _fig(reg, f"design.objects.{ds}.C", OBJECTS, cs, c,
             lambda ctx, d=ds: candidates(universe(d)[1], universe(d)[0]))
    kk = ("(S1 values: immune K = 1,963, 3,925, 7,850, 15,700 and 31,400; lung 2,450, 4,900, 9,800, 19,600 and "
          "39,200)")
    for ds, printed in (("immune", ("1,963", "3,925", "7,850", "15,700", "31,400")),
                        ("lung", ("2,450", "4,900", "9,800", "19,600", "39,200"))):
        for i, (kappa, p) in enumerate(zip(("2.5", "5", "10", "20", "40"), printed)):
            # K = floor(kappa |T| + 1/2) at the i-th kappa of the grid
            _fig(reg, f"design.motifs_budget.{ds}.kappa{kappa}", K_BUDGET, kk, p,
                 lambda ctx, d=ds, i=i: half_up(I.as_fraction(ctx.numbers(K_BUDGET, None, KAPPAS)[i]) * universe(d)[1]))
    kc = "(S1 values: immune 10, whose states hold 2.35% to 21.67% of the C3 cells; lung 8)"

    def k_ct(ctx, ds: str) -> int:
        return k_ct_of(ctx, c3_state_cells(ctx, ds))

    def shares(ctx):
        n = c3_state_cells(ctx, "immune")
        return Fraction(100 * int(n.min()), int(n.sum())), Fraction(100 * int(n.max()), int(n.sum()))
    _fig(reg, "design.k_choice.immune", K_CHOICE, kc, "10", lambda ctx: k_ct(ctx, "immune"))
    _fig(reg, "design.k_choice.immune.shares", K_CHOICE, kc, ("2.35", "21.67"), shares, kind="range",
         note="100 x the smallest and the largest state share of the 20,000 C3 cells, exact")
    _fig(reg, "design.k_choice.lung", K_CHOICE, kc, "8", lambda ctx: k_ct(ctx, "lung"))
    pr = ("(the immune E_ref base rate in C is 17,110 / 8,004,645 = 0.21%, S1 values, so a random top-K of 7,850 pairs "
          "holds about 17 reference pairs")

    def ref(ctx) -> int:
        return e_ref_pairs("immune", ctx.numbers(OBJECTS, None, DETECTION)[0])

    def c_immune() -> int:
        return candidates(universe()[1], universe()[0])

    def top_k(ctx) -> int:
        return half_up(I.as_fraction(ctx.numbers(PRECISION, None, PRIMARY_KAPPA)[0]) * universe()[1])
    _fig(reg, "design.precision.e_ref", PRECISION, pr, "17,110", ref,
         note="n_pairs of the E_ref row at the universe threshold of motifs.objects")
    _fig(reg, "design.precision.e_ref.directed", PRECISION,
         "the 17,110 are the directed (TF, target) pairs of E_ref (shared.edge_sets)", "17,110", ref,
         note="the same n_pairs, which the clause calls directed (TF, target) pairs")
    _fig(reg, "design.precision.C", PRECISION, pr, "8,004,645", lambda ctx: c_immune())
    _fig(reg, "design.precision.base_rate", PRECISION, pr, "0.21", lambda ctx: Fraction(100 * ref(ctx), c_immune()))
    _fig(reg, "design.precision.K", PRECISION, pr, "7,850", top_k)
    # 'about 17' at the unit of its last nonzero digit, the convention of the other 'about' figures
    _fig(reg, "design.precision.expected", PRECISION, pr, "17",
         lambda ctx: Fraction(top_k(ctx) * ref(ctx), c_immune()), kind="about", resolution=1,
         note="the expected E_ref pairs among K pairs drawn from C")
    scale = ("(immune U: 10,590 genes and 785 TFs at detection 0.10, and 20 donors with an eligible 3' block in the "
             "analysis states, the n_donors of the U row; S1 values of design_universe)")
    _fig(reg, "design.design_inputs.genes", DESIGN_INPUTS, scale, "10,590", lambda ctx: universe()[0])
    _fig(reg, "design.design_inputs.tfs", DESIGN_INPUTS, scale, "785", lambda ctx: universe()[1])
    _fig(reg, "design.design_inputs.donors", DESIGN_INPUTS, scale, "20", lambda ctx: universe_donors(),
         note="n_donors of the immune U row of design_universe.csv")


def _inputs(reg):
    tf = "(785 and 9,805 genes, S1 values of design_universe.csv)"
    _fig(reg, "design.inputs.tfs", INPUTS, tf, "785", lambda ctx: universe()[1])
    _fig(reg, "design.inputs.non_tfs", INPUTS, tf, "9,805", lambda ctx: universe()[0] - universe()[1])
    hub = "ceil(0.1 x 785) = 79"
    _fig(reg, "design.inputs.hub_tfs_U", INPUTS, hub, "785", lambda ctx: universe()[1])
    _fig(reg, "design.inputs.hub_tfs", INPUTS, hub, "79",
         lambda ctx: math.ceil(I.as_fraction(ctx.numbers(INPUTS, None, hub)[0]) * universe()[1]),
         note="ceil(0.1 |T_U|) TFs of s_hub, |T_U| of design_universe.csv")
    # the S1 values L_c / sigma_c of (ii), each anchored as '<state> <L_c> / <sigma_c>'
    entries = (("CD8-positive alpha-beta T cell", "3,759", "0.498"),
               ("CD4-positive alpha-beta T cell", "4,168", "0.569"), ("macrophage", "10,283", "0.891"),
               ("B cell", "4,460", "0.611"), ("neutrophil", "3,644", "0.436"),
               ("plasma cell", "7,301.5", "1.111"), ("natural killer cell", "4,631", "0.499"),
               ("classical monocyte", "10,543", "0.710"), ("mature NK T cell", "4,794", "0.639"),
               ("mast cell", "3,074", "0.528"))
    for i, (state, L, s) in enumerate(entries):
        anchor = f"{state} {L} / {s}"
        _fig(reg, f"design.inputs.library.{i}.L", INPUTS, anchor, L,
             lambda ctx, st=state: float(libs(ctx).loc[state_key(st)].lib_decontx_nondom_median))
        _fig(reg, f"design.inputs.library.{i}.sigma", INPUTS, anchor, s,
             lambda ctx, st=state: float(libs(ctx).loc[state_key(st)].sigma))

    def weighted(ctx):
        L, w = libs(ctx), state_shares(n_sub(ctx))
        w = w.reindex(L.index)
        gm = float(np.exp((w * np.log(L.lib_decontx_nondom_median)).sum()))
        rms = float(np.sqrt((w * L.sigma ** 2).sum()))
        return gm, rms
    both = "both weighted by the state shares of (iv) (S1 values 5,125 and 0.673)"
    _fig(reg, "design.inputs.geometric_mean", INPUTS, both, "5,125", lambda ctx: weighted(ctx)[0])
    _fig(reg, "design.inputs.rms_sigma", INPUTS, both, "0.673", lambda ctx: weighted(ctx)[1])
    comp = ("(S1 values: 20 donors with 3 to 694 cells, Kish effective number 8.55; 138 groups, 92 of them with >= 10 "
            "cells holding 3,816 cells, median 13 cells;")

    def donors(ctx):
        return arm(ctx).groupby("donor").nA.sum()

    def groups(ctx):
        return arm(ctx)[arm(ctx).nA > 0]

    def floor10(ctx):
        return int(ctx.numbers(INPUTS, None, comp)[6])       # [20, 3, 694, 8.55, 138, 92, 10, 3,816, 13]
    _fig(reg, "design.arm_a.donors", INPUTS, comp, "20", lambda ctx: int((donors(ctx) > 0).sum()))
    _fig(reg, "design.arm_a.donor_cells", INPUTS, comp, ("3", "694"),
         lambda ctx: (int(donors(ctx).min()), int(donors(ctx).max())), kind="range")
    _fig(reg, "design.arm_a.kish", INPUTS, comp, "8.55", lambda ctx: kish(donors(ctx))[0])
    _fig(reg, "design.arm_a.groups", INPUTS, comp, "138", lambda ctx: len(groups(ctx)))
    _fig(reg, "design.arm_a.groups_ge10", INPUTS, comp, "92", lambda ctx: int((groups(ctx).nA >= floor10(ctx)).sum()))
    _fig(reg, "design.arm_a.cells_ge10", INPUTS, comp, "3,816",
         lambda ctx: int(groups(ctx).nA[groups(ctx).nA >= floor10(ctx)].sum()))
    _fig(reg, "design.arm_a.group_median", INPUTS, comp, "13", lambda ctx: float(groups(ctx).nA.median()))
    kish_oc = "with D_Kish of the arm-A donor shares, 8.55"
    _fig(reg, "design.label_oc.kish", LABEL_OC, kish_oc, "8.55", lambda ctx: kish(donors(ctx))[0],
         note="the arm-A donor shares of sim.motifs_real_design_inputs (iv)")
    counts = (("CD8-positive alpha-beta T cell", "868"), ("CD4-positive alpha-beta T cell", "755"),
              ("macrophage", "636"), ("B cell", "473"), ("neutrophil", "343"), ("plasma cell", "315"),
              ("natural killer cell", "230"),
              ("classical monocyte", "182"), ("mature NK T cell", "104"), ("mast cell", "94"))
    for i, (state, p) in enumerate(counts):
        _fig(reg, f"design.arm_a.state.{i}", INPUTS, f"{state} {p}", p,
             lambda ctx, st=state: int(arm(ctx).groupby("state").nA.sum()[state_key(st)]))
    shares = ("(S1 values in the same order: 0.2167, 0.1888, 0.1587, 0.1184, 0.0860, 0.0787, 0.0574, 0.0459, 0.0260, "
              "0.0235)")
    for i, (state, _) in enumerate(counts):
        p = ("0.2167", "0.1888", "0.1587", "0.1184", "0.0860", "0.0787", "0.0574", "0.0459", "0.0260", "0.0235")[i]
        _fig(reg, f"design.inputs.share.{i}", INPUTS, shares, p,
             lambda ctx, st=state: float(state_shares(n_sub(ctx))[state_key(st)]))


def tier1_dims(ctx) -> tuple[int, int, int]:
    """(p, n, |T|) of arm A: p and n as sim.motifs_tier1 states them, |T| = round(p |T_U| / |U|) (half up)."""
    p = int(ctx.numbers(TIER1, None, DIMS)[0])
    n = int(ctx.numbers(TIER1, None, "O2, n = 4,000, p = 2,200 with")[0])
    return p, n, half_up(Fraction(p) * universe()[1] / universe()[0])


def _jackknife_tier1(reg):
    jk = "(immune S1 values: D = 20, D_Kish = 8.55, df = 7, t_7,0.975 = 2.365)"

    def donors(ctx):
        return sub(ctx).groupby("donor").n_b.sum()

    def df(ctx):
        return math.floor(kish(donors(ctx))[0]) - 1
    _fig(reg, "design.jackknife.D", JACKKNIFE, jk, "20", lambda ctx: len(donors(ctx)))
    _fig(reg, "design.jackknife.kish", JACKKNIFE, jk, "8.55", lambda ctx: kish(donors(ctx))[0])
    _fig(reg, "design.jackknife.df", JACKKNIFE, jk, "7", df)
    _fig(reg, "design.jackknife.t", JACKKNIFE, jk, "2.365", lambda ctx: float(stats.t.ppf(0.975, df(ctx))))
    _fig(reg, "design.jackknife.lung_donors", JACKKNIFE,
         "lung: the leave-one-donor-out range of theta_(-d) over its 4 donors", "4",
         lambda ctx: c3_blocks("lung").donor.nunique(), note="the donors of the lung C3 cells (motifs.cells)")
    dims = DIMS
    # every copy of the immune |T_U| and |U| that the text prints, each against design_universe.csv
    ratio_u = "equals the immune ratio 785 / 10,590 (S1"
    n_u = "close to the immune 20,000 / 10,590"
    _fig(reg, "design.tier1.tfs_U", TIER1, "|T| = round(2,200 x 785 / 10,590)", "785", lambda ctx: universe()[1])
    _fig(reg, "design.tier1.genes_U", TIER1, "|T| = round(2,200 x 785 / 10,590)", "10,590", lambda ctx: universe()[0])
    _fig(reg, "design.tier1.T", TIER1, dims, "163", lambda ctx: tier1_dims(ctx)[2])
    _fig(reg, "design.tier1.H", TIER1, dims, "2,037", lambda ctx: tier1_dims(ctx)[0] - tier1_dims(ctx)[2])
    _fig(reg, "design.tier1.ratio_A", TIER1, dims, "0.0741",
         lambda ctx: Fraction(tier1_dims(ctx)[2], tier1_dims(ctx)[0]))
    _fig(reg, "design.tier1.ratio_U", TIER1, ratio_u, "785", lambda ctx: universe()[1])
    _fig(reg, "design.tier1.ratio_U_genes", TIER1, ratio_u, "10,590", lambda ctx: universe()[0])
    _fig(reg, "design.tier1.n_over_p", TIER1, dims, "1.82",
         lambda ctx: Fraction(tier1_dims(ctx)[1], tier1_dims(ctx)[0]))
    _fig(reg, "design.tier1.n_over_p_U", TIER1, dims, "1.89",
         lambda ctx: Fraction(int(ctx.numbers(TIER1, None, n_u)[0]), universe()[0]))
    _fig(reg, "design.tier1.n_over_p_U_genes", TIER1, n_u, "10,590", lambda ctx: universe()[0])
    kk = ("K = 1,630 at kappa = 10 and K = 408 at kappa = 2.5 (top-K densities 0.0047 and 0.0012, against the "
          "application's 0.00098 at kappa = 10)")

    def kappa(ctx, i):
        return Fraction(str(ctx.numbers(TIER1, None, kk)[[1, 3][i]]))

    def K(ctx, i):
        return half_up(kappa(ctx, i) * tier1_dims(ctx)[2])

    def density(ctx, i):
        p, _, t = tier1_dims(ctx)
        return Fraction(K(ctx, i), candidates(t, p))
    _fig(reg, "design.tier1.K10", TIER1, kk, "1,630", lambda ctx: K(ctx, 0))
    _fig(reg, "design.tier1.K25", TIER1, kk, "408", lambda ctx: K(ctx, 1))
    _fig(reg, "design.tier1.density10", TIER1, kk, "0.0047", lambda ctx: density(ctx, 0))
    _fig(reg, "design.tier1.density25", TIER1, kk, "0.0012", lambda ctx: density(ctx, 1))

    def app_density(ctx):
        p, t = universe()
        return Fraction(half_up(kappa(ctx, 0) * t), candidates(t, p))
    _fig(reg, "design.tier1.density_app", TIER1, kk, "0.00098", app_density)
    comp = "the 20 donors and 10 states of sim.motifs_real_design_inputs (iv)"
    _fig(reg, "design.tier1.arm_a_donors", TIER1, comp, "20", lambda ctx: arm_a_count(ctx, "donor"))
    _fig(reg, "design.tier1.arm_a_states", TIER1, comp, "10", lambda ctx: arm_a_count(ctx, "state"))
    _fig(reg, "design.tier1.arm_a_k_ct", TIER1, "(iv) (k_ct = 10)", "10",
         lambda ctx: k_ct_of(ctx, arm(ctx).groupby("state").nA.sum(), SIM_K_CT),
         note="k_ct of an arm-A dataset: its cell types (the states) with >= 1% of the cells of (iv), by the "
              "simulation clause of motifs.k_choice")

    def k0s(ctx):
        return len(ctx.numbers(TIER1, None, ARM_M_GRID)[:3])

    def alternatives(ctx):
        return len(ctx.numbers(TIER1, None, ARM_M_GRID)[4:])
    # the arm-M counts follow from the texts alone (no table)
    _fig(reg, "design.tier1.null_cells", TIER1, ARM_M, "6", lambda ctx: k0s(ctx) * 2, tables=False,
         note="k0 x the two null regulations (none, phi = 0)")
    _fig(reg, "design.tier1.alt_cells", TIER1, ARM_M, "9", lambda ctx: k0s(ctx) * alternatives(ctx), tables=False)
    _fig(reg, "design.tier1.arm_m_datasets", TIER1, ARM_M, "1,050",
         lambda ctx: int(ctx.numbers(TIER1, None, ARM_M)[0]) * k0s(ctx) * 2
         + int(ctx.numbers(TIER1, None, ARM_M)[3]) * k0s(ctx) * alternatives(ctx), tables=False)


def _programs(reg):
    """The arm-A k0 = C - 1 + k_extra (sim.motifs_generator) that register entry 7's named cells, sim.motifs_tier1
    and motifs.label_oc_rule state, the type dimensions of A2 and the k_ct of an A1 dataset (the simulation clause
    of motifs.k_choice on the arm-A state counts of (iv))."""
    named = H.entry_field(7, "named_cells")
    a2 = "k0 = 29 (9 type dimensions plus 20 unlabelled programs"
    label = "(H_0^prog with k* >= k_ct = 10 > k0 = 9 by construction; R = 120)"
    for fid, key, field, anchor, cell, p in (
            ("design.e07.k0.a1", H.REGISTER, named, "(H_0^prog, k0 = 9)", "A1", "9"),
            ("design.e07.k0.a4", H.REGISTER, named, "arm A4 (k0 = 9, phi = 1.0)", "A4", "9"),
            ("design.tier1.k0.a1", TIER1, None, TIER1_A["A1"][0], "A1", "9"),
            ("design.tier1.k0.a2", TIER1, None, a2, "A2", "29"),
            ("design.tier1.k0.a3", TIER1, None, "A3: H_0^FFL, k0 = 9", "A3", "9"),
            ("design.tier1.k0.a4", TIER1, None, "A4: k0 = 9", "A4", "9"),
            ("design.label_oc.k0", LABEL_OC, None, label, "A1", "9")):
        _fig(reg, fid, key, anchor, p, lambda ctx, c=cell: arm_a_k0(ctx, c), field=field,
             note="k0 = C - 1 + k_extra, C the immune analysis states (design_universe.csv)")
    _fig(reg, "design.tier1.type_dims", TIER1, a2, "9", lambda ctx: type_dimensions(),
         note="C - 1, C the immune analysis states (design_universe.csv)")
    _fig(reg, "design.label_oc.k_ct", LABEL_OC, label, "10",
         lambda ctx: k_ct_of(ctx, arm(ctx).groupby("state").nA.sum(), SIM_K_CT),
         note="k_ct of an A1 dataset: its cell types (the states) with >= 1% of the cells of (iv), by the simulation "
              "clause of motifs.k_choice")


def _metrics(reg):
    """The dataset counts of sim.motifs_metrics: the R of sim.motifs_tier1 summed over the cells each row names."""
    def k0s(ctx):
        return len(ctx.numbers(TIER1, None, ARM_M_GRID)[:3])

    def r_null(ctx):
        return int(ctx.numbers(TIER1, None, ARM_M)[0])           # [100, 6, 0, 50, 9, 1,050]

    def r_alt(ctx):
        return int(ctx.numbers(TIER1, None, ARM_M)[3])

    def clo(ctx):
        v = ctx.numbers(TIER1, None, CLO)                        # [2,000, 3, 0, 1.0, 50]
        return len(v[2:4]) * int(v[-1])

    def a1_a3(ctx):
        return tier1_r(ctx, "A1") + tier1_r(ctx, "A3")

    def s2(ctx):
        first, last = (int(v) for v in ctx.numbers(TIER1, None, S2_REPS))
        return last - first + 1
    for fid, anchor, p, f in (
            ("design.metrics.size_m", "in the three arm-M phi = 0 cells (300 datasets;", "300",
             lambda ctx: k0s(ctx) * r_null(ctx)),
            ("design.metrics.size_clo", "in both CLO cells (100 datasets)", "100", clo),
            ("design.metrics.size_a", "in A1 and A3 (170 datasets;", "170", a1_a3),
            ("design.metrics.power", "of the three arm-M phi = 1.0 cells (150 datasets)", "150",
             lambda ctx: k0s(ctx) * r_alt(ctx)),
            ("design.metrics.s2_r", "and R (40 at the F1 R)", "40", s2),
            ("design.metrics.closure_a_datasets", "the number of datasets pooled (170 at the F1 R)", "170", a1_a3)):
        _fig(reg, fid, METRICS, anchor, p, f, tables=False)          # the R of the texts alone (no table)
    k25 = "at kappa = 2.5 (K = 408)"
    _fig(reg, "design.metrics.K25", METRICS, k25, "408",
         lambda ctx: half_up(I.as_fraction(ctx.numbers(METRICS, None, k25)[0]) * tier1_dims(ctx)[2]))


def _others(reg):
    types = ("(arm M, n = 2,000: k0 = 3: 919, 551, 331, 199 cells; k0 = 8: 808, 485, 291, 174, 105, 63, 38, 23, 13 "
             "cells;")
    base = "shares proportional to 0.6^c"

    def type_counts(ctx, k0: int) -> np.ndarray:
        """The k0 + 1 type counts at the arm-M n: shares proportional to b^c, with b as printed (exact; no table)."""
        b = I.as_fraction(ctx.numbers(GENERATOR, None, base)[0])
        return largest_remainder([b ** c for c in range(1, k0 + 2)], int(ctx.numbers(GENERATOR, None, types)[0]))
    for k0, printed in ((3, ("919", "551", "331", "199")),
                        (8, ("808", "485", "291", "174", "105", "63", "38", "23", "13"))):
        for c, p in enumerate(printed):
            anchor = "k0 = 3: 919, 551, 331, 199 cells" if k0 == 3 else \
                "k0 = 8: 808, 485, 291, 174, 105, 63, 38, 23, 13 cells"
            _fig(reg, f"design.generator.types.k{k0}.{c}", GENERATOR, anchor, p,
                 lambda ctx, k0=k0, c=c: int(type_counts(ctx, k0)[c]), tables=False)
    _fig(reg, "design.generator.arm_a_states", GENERATOR,
         "arm A: the 10 immune analysis states with the shares of sim.motifs_real_design_inputs (iv)", "10",
         lambda ctx: analysis_states(), note="the immune analysis states of design_universe.csv")
    _fig(reg, "design.generator.arm_a_donors", GENERATOR,
         "donors (arm A only): the 20 donors of sim.motifs_real_design_inputs (iv)", "20",
         lambda ctx: arm_a_count(ctx, "donor"))
    arcs = ("15|T| TF->target and 1.5|T| TF->TF arcs (1,500 and 150 at |T| = 100; 2,445 and 245 at |T| = 163)")
    for fid, p, f_i, t_i in (("design.generator.arcs.t100.target", "1,500", 0, 4),
                             ("design.generator.arcs.t100.tf", "150", 1, 4),
                             ("design.generator.arcs.t163.target", "2,445", 0, 7),
                             ("design.generator.arcs.t163.tf", "245", 1, 7)):
        # [15, 1.5, 1,500, 150, 100, 2,445, 245, 163]: the factor times the |T| it is stated at, unrounded (no table)
        _fig(reg, fid, GENERATOR, arcs, p, lambda ctx, f_i=f_i, t_i=t_i: I.as_fraction(
            ctx.numbers(GENERATOR, None, arcs)[f_i]) * int(ctx.numbers(GENERATOR, None, arcs)[t_i]), tables=False)
    # the |T| of the second pair is arm A's, which sim.motifs_tier1 derives from the table
    _fig(reg, "design.generator.arm_a_T", GENERATOR, arcs, "163", lambda ctx: tier1_dims(ctx)[2],
         note="the arm-A |T| of sim.motifs_tier1, round(p |T_U| / |U|) half up (design_universe.csv)")
    # the rounding clause, [1.5, 163, 244.5, 245]: its factor (that of the TF->TF arcs, '1.5|T|'), the product of its
    # own factor and |T|, and the rounding half up of that product
    half = "each arc count rounded half up (1.5 x 163 = 244.5 gives 245)"

    def product(ctx):
        factor, t = ctx.numbers(GENERATOR, None, half)[:2]
        return I.as_fraction(factor) * int(t)
    _fig(reg, "design.generator.arcs.half_up.factor", GENERATOR, half, "1.5",
         lambda ctx: I.as_fraction(ctx.numbers(GENERATOR, None, arcs)[1]), tables=False,
         note="the factor of the TF->TF arcs, 1.5|T|")
    _fig(reg, "design.generator.arcs.half_up.product", GENERATOR, half, "244.5", product, tables=False)
    _fig(reg, "design.generator.arcs.half_up.count", GENERATOR, half, "245", lambda ctx: half_up(product(ctx)),
         tables=False, note="floor(x + 1/2) of the product, the rounding that the clause states")
    _fig(reg, "design.generator.arcs.half_up.T", GENERATOR, half, "163", lambda ctx: tier1_dims(ctx)[2],
         note="the arm-A |T| of sim.motifs_tier1, round(p |T_U| / |U|) half up (design_universe.csv)")
    s = "(design_libraries.csv, 3p rows; S1 value 4,545.5)"
    _fig(reg, "design.cond_generator.S", COND_GEN, s, "4,545.5",
         lambda ctx: float(library_rows().lib_decontx_nondom_median.median()))
    depth = "S1 values 10,543, classical monocyte, and 3,074, mast cell"

    def extreme(which: str, state: str) -> float:
        """The largest or smallest state median lib_decontx_nondom of the immune analysis states, at the state the
        key names (ValueError when it is another state's)."""
        med = library_rows().lib_decontx_nondom_median
        got = med.idxmax() if which == "largest" else med.idxmin()
        if got != state:
            raise ValueError(f"the {which} state median is that of {got}, not of {state}")
        return float(med[got])
    _fig(reg, "design.cond_s1.depth_largest", COND_S1, depth, "10,543",
         lambda ctx: extreme("largest", "classical monocyte"))
    _fig(reg, "design.cond_s1.depth_smallest", COND_S1, depth, "3,074", lambda ctx: extreme("smallest", "mast cell"))
    _fig(reg, "design.eligibility.lung_donors", ELIGIBILITY,
         "lung: an edge-state needs both genes in the lung U_k and all 4 donors with a passing block", "4",
         lambda ctx: universe_donors("lung"), note="n_donors of the lung U row of design_universe.csv")
    a = "(160,090 cells; S1 values from design_blocks.csv: Kish effective number 8.56, largest weight 0.173)"

    def w():
        return c3_blocks("immune").groupby("donor").n_in_cap.sum()
    _fig(reg, "design.assoc.cells", ASSOC, a, "160,090", lambda ctx: int(w().sum()))
    _fig(reg, "design.assoc.kish", ASSOC, a, "8.56", lambda ctx: kish(w())[0])
    _fig(reg, "design.assoc.largest", ASSOC, a, "0.173", lambda ctx: kish(w())[1])
    _fig(reg, "design.assoc.donors", ASSOC, "the J_d = 20 immune 10x 3' analysis donors", "20",
         lambda ctx: len(w()))


def _run_split(reg):
    """The donor clusters of the cell-level tests of the C1 run split that shared.mc_interval quotes: the donors of
    the run-split blocks pooled over the immune states, and the fewest and the most per state."""
    def per_state(ctx):
        n = run_split_blocks(ctx).groupby("state").donor.nunique()
        return int(n.min()), int(n.max())
    _fig(reg, "design.mc_interval.run_split.pool", MC_INTERVAL, RUN_SPLIT_DONORS, "17",
         lambda ctx: run_split_blocks(ctx).donor.nunique(),
         note="the donors of the run-split blocks of cond.placebo_run_split (design_runs.csv)")
    _fig(reg, "design.mc_interval.run_split.states", MC_INTERVAL, RUN_SPLIT_DONORS, ("5", "15"), per_state,
         kind="range", note="the fewest and the most donors of a state's run-split blocks")


def _lineages(reg):
    m7 = ("(kish_donors of design_lineages.csv: 8.07, 7.61 and 3.75 for B_plasma, mono_macro and AT2_AT1, so df = "
          "7.07, 6.61 and 2.75; S1 values)")
    for name, k, df in zip(LINEAGES, ("8.07", "7.61", "3.75"), ("7.07", "6.61", "2.75")):
        _fig(reg, f"design.lineages.kish.{name}", M7, m7, k, lambda ctx, n=name: float(lineage(n).kish_donors))
        _fig(reg, f"design.lineages.df.{name}", M7, m7, df, lambda ctx, n=name: float(lineage(n).kish_donors) - 1)
    inputs = ("N_L = 31,779 / 18,641 / 2,794 lineage cells with a finite DPT, D_L = 16 / 12 / 4 donors, D_Kish = "
              "8.07 / 7.61 / 3.75, n_O = 3,052 / 3,050 / 3,270 (B_plasma / mono_macro / AT2_AT1; design_lineages.csv)")
    for column, printed in (("n_cells", ("31,779", "18,641", "2,794")), ("n_donors", ("16", "12", "4")),
                            ("kish_donors", ("8.07", "7.61", "3.75")), ("n_O", ("3,052", "3,050", "3,270"))):
        for name, p in zip(LINEAGES, printed):
            _fig(reg, f"design.lineages.inputs.{column}.{name}", LEADLAG_INPUTS, inputs, p,     # N_L: n_l
                 lambda ctx, n=name, c=column: float(n_l(n) if c == "n_cells" else lineage(n)[c]))
    for fid, key, anchor in (("design.lineages.rho_lib.inputs", LEADLAG_INPUTS,
                              "rho_lib = 0.365 (B_plasma libsize_placebo_spearman)"),
                             ("design.lineages.rho_lib.ofat", LEADLAG_OFAT,
                              "rho_lib = 0.365, B_plasma's libsize_placebo_spearman (S1 value, design_lineages.csv)")):
        _fig(reg, fid, key, anchor, "0.365", lambda ctx: float(lineage("B_plasma").libsize_placebo_spearman))
    trend = ("f_i rises linearly in u* from 0.369 to 0.581, the nonlibrary_fraction_median of B cell and of plasma "
             "cell in the immune 3' stratum (S1 values, design_libraries.csv)")
    for state, p in (("B cell", "0.369"), ("plasma cell", "0.581")):
        _fig(reg, f"design.lineages.ofat.nonlibrary.{state.replace(' ', '_')}", LEADLAG_OFAT, trend, p,
             lambda ctx, s=state: float(library_row("immune", "3p", s).nonlibrary_fraction_median))
    cells = "n = 7,900 for B_plasma (N_L = 31,779) and 4,700 for mono_macro (N_L = 18,641)"
    rule = "n = round(N_L/4, -2)"

    def mimic_n(ctx, name: str) -> int:
        divisor, digits = ctx.numbers(LEADLAG_MIMIC, None, rule)      # [4, -2]
        n = I.round_half_up(Fraction(n_l(name), int(divisor)), Decimal(10) ** -int(digits))
        return int(n)
    for name, n, printed_n_l in (("B_plasma", "7,900", "31,779"), ("mono_macro", "4,700", "18,641")):
        _fig(reg, f"design.mimic.n.{name}", LEADLAG_MIMIC, cells, n, lambda ctx, nm=name: mimic_n(ctx, nm),
             note="round(N_L/4, -2) half up (no tie at these N_L)")
        _fig(reg, f"design.mimic.n_l.{name}", LEADLAG_MIMIC, cells, printed_n_l,
             lambda ctx, nm=name: n_l(nm))
    donors = "spread over L's D_L real donors (16 and 12, S1 values)"
    for name, p in (("B_plasma", "16"), ("mono_macro", "12")):
        _fig(reg, f"design.mimic.donors.{name}", LEADLAG_MIMIC, donors, p,
             lambda ctx, nm=name: int(lineage(nm).n_donors))
    _fig(reg, "design.mimic.full_n", LEADLAG_MIMIC, "the design of mimic_B_plasma at n = N_L = 31,779", "31,779",
         lambda ctx: n_l("B_plasma"), note="fullmimic_B_plasma: n = N_L of B_plasma")
    gap = "(leadlag.gap_flag; B_plasma: gap statistic 0.215, flagged;"

    def gap_statistic(ctx) -> float:
        row = lineage("B_plasma")
        if not bool(row.gap_flag):
            raise ValueError("design_lineages.csv does not flag the B_plasma gap, which the key calls flagged")
        return float(row.gap)
    _fig(reg, "design.mimic.gap", LEADLAG_MIMIC, gap, "0.215", gap_statistic)
    # the donor-rule outcome, stated by the precondition of entry 5 and restated by sim.leadlag_mimic and
    # shared.s1_reference_run: B_plasma passes (is evaluated), mono_macro and AT2_AT1 are under M7c
    outcome = (("11", "16", True), ("6", "12", False), ("2", "4", False))
    for where, key, field, anchor in (
            ("", H.REGISTER, H.entry_field(5, "precondition"),
             "B_plasma (11 of 16 donors) is evaluated; mono_macro (6 of 12) and AT2_AT1 (2 of 4) are under M7c and are "
             "'descriptive' by design"),
            (".mimic", LEADLAG_MIMIC, None,
             "B_plasma passes leadlag.donor_rule (11 of 16 donors), mono_macro (6 of 12) and AT2_AT1 (2 of 4) are "
             "under M7c"),
            (".s1_run", S1_RUN, None,
             "(leadlag.donor_rule: B_plasma passes with 11 of 16 donors; mono_macro, 6 of 12, and AT2_AT1, 2 of 4, are "
             "under M7c)")):
        for name, (passing, donors_n, passes) in zip(LINEAGES, outcome):
            _fig(reg, f"design.lineages.donor_rule{where}.{name}", key, anchor, passing,
                 lambda ctx, n=name, ok=passes: donor_rule_outcome(n, ok), field=field,
                 note="the donors passing leadlag.donor_rule if the outcome is the stated one, else -1")
            _fig(reg, f"design.lineages.donors{where}.{name}", key, anchor, donors_n,
                 lambda ctx, n=name: int(lineage(n).n_donors), field=field)
    crit = "(it does: 11 of 16 donors)"
    _fig(reg, "design.lineages.donor_rule.criterion", H.REGISTER, crit, "11",
         lambda ctx: donor_rule_outcome("B_plasma", True), field=H.entry_field(5, "criterion"))
    _fig(reg, "design.lineages.donors.criterion", H.REGISTER, crit, "16", lambda ctx: int(lineage("B_plasma").n_donors),
         field=H.entry_field(5, "criterion"))
