"""S1 design values of the F1 keys that no other entry module covers, from the committed design tables (exact).

Every figure here is a value of the S1 run (shared.s1_reference_run) that a key quotes and that the committed design
tables of data/sagmb/tables determine; the values of register entries 3 and 10-13 and those of the keys that
``entries_design`` covers are left to those modules.

* shared.edge_sets: the immune E_ref pairs, E1 at the four J_min it names and E2 before the R2_t screen per lineage
  (design_edge_sets.csv: the E_ref and E1 rows at the universe threshold of shared.universe_detection, the 'E2
  lineage detection' rows of the lineage's dataset at the screen detection that the key states); sim.cond_s4b: |E1|
  at the four J* it names; assoc.e4: E1 with its TFs and targets at the four J, E2 before the screen of the primary
  lineages, the TFs and E genes that the screen keeps of those detected (n_tf_screen of n_tf_detect10, n_E_screen of
  n_E_detect10 of design_lineages.csv), and the donors that keep C4 out of lung (with its distinct unordered splits
  into halves and their sizes) and kidney (n_donors of their U rows of design_universe.csv) and out of the 10x 5'
  stratum (the immune donors with a 5' label block holding QC cells, design_blocks.csv).
* assoc.splits: J_d, the donors of the eligible immune 10x 3' blocks of the analysis states, and the closing size
  ceil(J_d / 2); assoc.score_m: |T| of the immune U row (design_universe.csv) and K = 40 |T|.
* motifs.closure_test: df = floor(D_Kish) - 1 of the real donor folds, for the application (the donor shares of the
  C3 subsample of motifs.cells) and for arm A (the donor shares of sim.motifs_real_design_inputs (iv)), with D_Kish
  exact from the integer donor cell counts (:func:`kish_exact`), so that no float error takes the floor one below an
  integer D_Kish.
* sim.motifs_methods: the simulated donors of the arm-A jackknife (the donors of (iv), which sim.motifs_generator gives
  every arm-A dataset) and the df = floor(D_Kish) - 1 of the arm-A labels with its D_Kish of the arm-A donor shares
  (both exact, :func:`kish_exact`).
* motifs.outputs: the rows of motifs_edge_properties.csv, one per edge of G_K of each of the two scores S1 and S2 in
  each C3 dataset (immune and lung; motifs.cells) at the primary kappa, K = floor(kappa |T| + 1/2) (motifs.budget)
  with |T| of the dataset's U row of design_universe.csv.
* sim.cond_compositional: the q25 and q75 nonlibrary fractions of plasma cell and of B cell (immune 3p rows of
  design_libraries.csv); sim.cond_metrics: the largest and the smallest state depth of factor (ii) of sim.cond_s1;
  sim.cond_run: the 3p label blocks of the immune analysis states with in-cap cells in at least the stated number of
  10X runs and the quartiles, by linear interpolation (numpy's default), of their largest-run share of in-cap cells
  (design_runs.csv; the analysis states are the regime-eligible immune 3p rows of design_libraries.csv).
* The C1 placebos: the donor clusters of the run split pooled over the states and per state with their Korn-Graubard
  df factors (z_0.975 / t_(0.975, C - 1))^2 (shared.mc_interval exception (3)), the fewest distinct donor splits
  over the states of the donor split and the fewest coin draws of the M2 run split over its states
  (cond.placebo_reporting), and the run-split blocks and label vectors of the two states that cond.placebo_run_split
  names; the run split is that of ``entries_design.run_split_blocks`` (the rule read from cond.placebo_run_split).
* cond.lung: the lung donors (n_donors of the lung U row of design_universe.csv) at each place the key names them,
  and the smallest two-sided p of the exact sign-flip test over them, 2 / 2^D.
* C2 (design_lineages.csv): n_O of each lineage (sim.leadlag_dgp), the plasmode_spearman of each lineage
  (sim.leadlag_plasmode), and N_L of AT2_AT1 with the number of donor halves of its mimic (sim.leadlag_tier2).  N_L is
  the lineage cells with a finite full-data DPT (sim.leadlag_inputs), n_cells - n_lib_O_excluded - n_nonfinite
  (:func:`finite_dpt_cells`: n_cells counts every lineage cell, the ordering leaves the n_lib_O_excluded cells out
  with a NaN DPT, and n_nonfinite counts those with an infinite one); the donor halves are its distinct
  donor-balanced halves (every subset of floor(D/2) or ceil(D/2) of its D_L donors), all of them while fewer than
  S_sim exist (sim.leadlag_pseudotime_modes).

The tables are read through the helpers of ``entries_design`` (``table`` and the helpers built on it), and each
figure is registered through its ``_fig``: through ``sagmb.data.pinning.pinned_path`` once
data/sagmb/tables/sim_design_inputs.csv exists, with ``pinned_inputs`` declared exactly when that table exists at the
registration, and directly from ``sagmb.common.TABLES`` before (see ``entries_design``).  :func:`register` clears the
cached reads first, so that every registration reads the tables afresh.  No figure here reads a marginals or
pseudotime output: every S1 value that the keys quote is held by a committed table, and a quantity that only such an
output holds is stated as its derivation rule (sim.design_inputs) or as written by its stage (the sizes after the
R2_t screen of assoc.e4), with no value to compare.  The design constants (the J values, the detection threshold,
the run and donor minima, the coin-vector rule, kappa = 40 of assoc.score_m, the primary kappa of motifs.outputs, the
1 of floor(D_Kish) - 1, S_sim) are read from the texts.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from sagmb.sim import intervals as I
from sim_arithmetic import entries_design as D

EDGE_SETS = "shared.edge_sets"
UNIVERSE = "shared.universe_detection"
S4B = "sim.cond_s4b"
E4 = "assoc.e4"
SPLITS = "assoc.splits"
SCORE_M = "assoc.score_m"
CLOSURE = "motifs.closure_test"
METHODS = "sim.motifs_methods"
OUTPUTS = "motifs.outputs"
COMPOSITIONAL = "sim.cond_compositional"
COND_RUN = "sim.cond_run"
COND_METRICS = "sim.cond_metrics"
REPORTING = "cond.placebo_reporting"
RUN_SPLIT = D.RUN_SPLIT                       # cond.placebo_run_split
DONOR_SPLIT = "cond.placebo_donor_split"
LUNG = "cond.lung"
LEADLAG_DGP = "sim.leadlag_dgp"
TIER2 = "sim.leadlag_tier2"
PLASMODE = "sim.leadlag_plasmode"
MODES = "sim.leadlag_pseudotime_modes"
PRIMARY = ("B_plasma", "mono_macro")
C3_DATASETS = ("immune", "lung")                # motifs.cells: kidney has no C3 analysis
EDGE_SCORES = ("S1", "S2")                      # the scores of motifs_edge_properties.csv that motifs.outputs names

# anchors of the design constants read from the texts
EDGE_SETS_SCREEN = "on the lineage's cells (detection >= 0.10 and R2_t >= 0.01)"
E4_SCREEN = "(both genes: detection >= 0.10 and R2_t >= 0.01)"
RUNS_MIN = "with in-cap cells in >= 2 runs (design_runs.csv"
DONOR_SPLIT_MIN = "for each analysis state with >= 8 donors with an eligible block"
COIN = ("200 seeded coin vectors per state (stream cond.placebo_run.coin.<state>.<sss>; when the state has b_k <= 8 "
        "run-split blocks, all 2^(b_k - 1) label vectors")                   # [200, 8, 2, 1]
S_SIM = "with S_sim = 100 halves (50 complementary pairs; all distinct halves when fewer exist)"
CLOSURE_DF = "arm A and application: real donor folds (df = floor(D_Kish) - 1, 7 at the S1 values)"   # [1, 7]
QUARTILES = (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4))


# ----------------------------------------------------------------------------- tables
def universe_threshold(ctx) -> float:
    """The detection threshold of the universes U and U_k (shared.universe_detection)."""
    return float(ctx.texts[UNIVERSE])


def edge_set(ctx, dataset: str, name: str, column: str = "n_pairs", **match) -> int:
    """``column`` of the one row of design_edge_sets.csv of ``dataset`` and edge set ``name`` at the universe threshold
    of shared.universe_detection and the other column values given (a string compared as text, a number by value)."""
    e = D.table("design_edge_sets.csv")
    m = (e.dataset == dataset) & (e.edge_set == name) & np.isclose(e.universe_threshold, universe_threshold(ctx))
    for col, v in match.items():
        m &= (e[col] == v) if isinstance(v, str) else np.isclose(e[col], float(v))
    r = e[m]
    if len(r) != 1:
        raise ValueError(f"design_edge_sets.csv has {len(r)} rows of {dataset} {name} at {match}")
    return int(r[column].iloc[0])


def e1(ctx, j: int, column: str = "n_pairs") -> int:
    """|E1| (or its TFs or targets) of the immune dataset at J_min = j."""
    return edge_set(ctx, "immune", "E1", column, j_min=j)


def e2_detection(ctx, lineage: str, detection) -> int:
    """The E_ref pairs of the lineage's dataset whose two genes pass the lineage detection ``detection`` (E2 before the
    R2_t screen)."""
    return edge_set(ctx, str(D.lineage(lineage).dataset), "E2 lineage detection", lineage=lineage,
                    detection_threshold=detection)


def c3_donors_per_state() -> dict:
    """The donors with an eligible immune 10x 3' label block, per analysis state (``entries_design.c3_blocks``)."""
    return D.c3_blocks("immune").groupby("state").donor.nunique().to_dict()


def run_shares(ctx) -> list[Fraction]:
    """The largest-run share of in-cap cells (the largest n_in_cap of a block's 10X runs over their sum) of every 3p
    label block of the immune analysis states with in-cap cells in at least the stated number of runs (sim.cond_run;
    design_runs.csv), exact and sorted."""
    least = int(ctx.numbers(COND_RUN, None, RUNS_MIN)[0])
    r = D.table("design_runs.csv")
    r = r[(r.dataset == "immune") & (r.stratum == "3p") & r.state.isin(set(D.library_rows().index))]
    out = []
    for _, runs in r.groupby("block_id").n_in_cap:
        n = [int(x) for x in runs]
        if sum(x > 0 for x in n) >= least:
            out.append(Fraction(max(n), sum(n)))
    return sorted(out)


def quantile_linear(xs: list[Fraction], p: Fraction) -> Fraction:
    """The p-quantile of sorted ``xs`` by linear interpolation between order statistics (numpy's default 'linear'),
    exact."""
    h = (len(xs) - 1) * p
    lo = math.floor(h)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (h - lo) * (xs[hi] - xs[lo])


def run_split_donors(ctx) -> tuple[int, dict]:
    """The donor clusters of the run split's cell-level tests: pooled over the immune analysis states, and per state."""
    b = D.run_split_blocks(ctx)
    return int(b.donor.nunique()), b.groupby("state").donor.nunique().to_dict()


def coin_draws(ctx, blocks: int) -> int:
    """The coin draws of a state's M2 run-split test with ``blocks`` run-split blocks: all 2^(b_k - 1) label vectors
    when b_k is at most the enumeration limit, else the seeded coin vectors (cond.placebo_run_split)."""
    draws, limit, base, one = (int(v) for v in ctx.numbers(RUN_SPLIT, None, COIN))
    return base ** (blocks - one) if blocks <= limit else draws


def run_split_blocks_of(ctx, state: str) -> int:
    """The run-split blocks b_k of one immune analysis state (``entries_design.run_split_blocks``)."""
    return int((D.run_split_blocks(ctx).state == state).sum())


def distinct_splits(j: int) -> int:
    """The distinct unordered splits of j donors into halves of floor(j/2) and ceil(j/2) donors."""
    return math.comb(j, j // 2) // (2 if j % 2 == 0 else 1)


def balanced_halves(d: int) -> int:
    """The distinct donor halves of d donors balanced by donor, in complementary pairs (leadlag.half_samples; half a
    holds floor(d/2) donors): every subset of floor(d/2) or of ceil(d/2) donors."""
    return math.comb(d, d // 2) * (1 if d % 2 == 0 else 2)


def finite_dpt_cells(name: str) -> int:
    """N_L of a lineage: its cells with a finite full-data DPT (sim.leadlag_inputs).  n_cells of design_lineages.csv
    counts every lineage cell (the rows of the pseudotime stage's cells.parquet); of those, the full-data ordering
    leaves the n_lib_O_excluded cells out (lib_O <= 0, a NaN DPT), and n_nonfinite counts the cells it orders with an
    infinite DPT (outside the root's connected component), so that N_L = n_cells - n_lib_O_excluded - n_nonfinite
    (the cells of cells.parquet whose column 'finite' is true); ``entries_design.n_l``, which the design figures of
    N_L read too."""
    return D.n_l(name)


def lung_donors() -> int:
    """n_donors of the lung U row of design_universe.csv: the lung donors with an eligible 10x 3' block in the lung
    analysis states (``entries_design.universe_donors``)."""
    return D.universe_donors("lung")


def five_prime_donors() -> int:
    """The immune donors with a 10x 5' label block holding QC cells (design_blocks.csv)."""
    b = D.table("design_blocks.csv")
    return int(b[(b.dataset == "immune") & (b.stratum == "5p") & (b.n_qc > 0)].donor.nunique())


def arm_a_donor_cells(ctx):
    """The cells of each donor of the arm-A composition (sim.motifs_real_design_inputs (iv))."""
    return D.arm(ctx).groupby("donor").nA.sum()


def kish_exact(cells) -> Fraction:
    """D_Kish = 1 / sum_d w_d^2 over the donor cell shares w_d (motifs.jackknife), that is (sum_d n_d)^2 / sum_d n_d^2
    of the integer donor cell counts n_d given, exact: the floor of floor(D_Kish) - 1 and the rounding of D_Kish at its
    printed resolution do not depend on float error (the float of ``entries_design.kish`` is 9.999999999999996 for 10
    donors of equal counts, whose floor is one below)."""
    n = [int(c) for c in cells]
    return Fraction(sum(n) ** 2, sum(c * c for c in n))


def kish_df(ctx, cells, key: str = CLOSURE, anchor: str = CLOSURE_DF) -> int:
    """df = floor(D_Kish) - 1 of the real donor folds (motifs.jackknife), D_Kish exact (:func:`kish_exact`) over the
    donor cell counts given; the 1 is read from ``anchor`` of the key that states the df (motifs.closure_test by
    default)."""
    one = int(ctx.numbers(key, None, anchor)[0])
    return math.floor(kish_exact(cells)) - one


# ----------------------------------------------------------------------------- registration
def register(reg):
    D.clear_caches()        # every registration reads the tables afresh, by the state that its figures declare
    _edge_sets(reg)
    _assoc(reg)
    _closure(reg)
    _motifs_methods(reg)
    _outputs(reg)
    _c1_libraries_runs(reg)
    _c1_placebos(reg)
    _lung(reg)
    _c2(reg)


def _fig(reg, fid, key, anchor, printed, recompute, kind="exact", **kw):
    """One figure that reads the committed design tables (``entries_design._fig``)."""
    D._fig(reg, fid, key, anchor, printed, recompute, kind=kind, **kw)


def _edge_sets(reg):
    """The S1 edge-set sizes of shared.edge_sets, sim.cond_s4b and assoc.e4 (design_edge_sets.csv)."""
    e_ref = "S1 values (design_edge_sets.csv): immune E_ref 17,110 pairs"
    _fig(reg, "s1.edge_sets.e_ref", EDGE_SETS, e_ref, "17,110",
         lambda ctx: D.e_ref_pairs("immune", universe_threshold(ctx)),
         note="the immune E_ref row at the universe threshold of shared.universe_detection")
    e1_sizes = ("12,638", "12,597", "11,290", "6,222")
    for key, anchor in ((EDGE_SETS, "E1 12,638, 12,597, 11,290 and 6,222 pairs at J_min 5, 8, 12 and 16"),
                        (S4B, "S1 values |E1| = 12,638 / 12,597 / 11,290 / 6,222 edges at J* = 5 / 8 / 12 / 16")):
        name = key.split(".")[1]
        for i, p in enumerate(e1_sizes):
            # [12,638, 12,597, 11,290, 6,222, 5, 8, 12, 16]: the i-th |E1| at the i-th J of the same passage, v[4 + i]
            _fig(reg, f"s1.{name}.e1.{i}", key, anchor, p,
                 lambda ctx, k=key, a=anchor, i=i: e1(ctx, int(ctx.numbers(k, None, a)[4 + i])))
    e2 = "E2 before the R2_t screen 9,146 (B_plasma), 11,573 (mono_macro) and 12,634 (AT2_AT1)"
    for name, p in zip(D.LINEAGES, ("9,146", "11,573", "12,634")):
        _fig(reg, f"s1.edge_sets.e2_detection.{name}", EDGE_SETS, e2, p,
             lambda ctx, n=name: e2_detection(ctx, n, ctx.numbers(EDGE_SETS, None, EDGE_SETS_SCREEN)[0]),
             note="the 'E2 lineage detection' row at the screen detection of shared.edge_sets")
    held = ("E1 holds 12,638 / 12,597 / 11,290 / 6,222 pairs at J = 5 / 8 / 12 / 16 (380 / 379 / 354 / 240 TFs; "
            "2,829 / 2,820 / 2,591 / 1,639 targets)")
    for column, printed in (("n_pairs", e1_sizes), ("n_tfs", ("380", "379", "354", "240")),
                            ("n_targets", ("2,829", "2,820", "2,591", "1,639"))):
        for i, p in enumerate(printed):
            # [12,638, ..., 6,222, 5, 8, 12, 16, 380, ..., 240, 2,829, ..., 1,639]: the J of the i-th value is v[4 + i]
            _fig(reg, f"s1.e4.e1.{column}.{i}", E4, held, p,
                 lambda ctx, c=column, i=i: e1(ctx, int(ctx.numbers(E4, None, held)[4 + i]), c))
    before = "before the R2_t screen, 9,146 (B_plasma) and 11,573 (mono_macro) E_ref pairs pass the lineage detection"
    for name, p in zip(PRIMARY, ("9,146", "11,573")):
        _fig(reg, f"s1.e4.e2_detection.{name}", E4, before, p,
             lambda ctx, n=name: e2_detection(ctx, n, ctx.numbers(E4, None, E4_SCREEN)[0]),
             note="the 'E2 lineage detection' row at the screen detection of assoc.e4")
    screen = ("the screen keeps 405 of 598 detected TFs and 3,871 of 5,115 detected E genes in B_plasma, and 422 of "
              "622 and 4,146 of 5,594 in mono_macro")
    for name, values in zip(PRIMARY, (("405", "598", "3,871", "5,115"), ("422", "622", "4,146", "5,594"))):
        for column, p in zip(("n_tf_screen", "n_tf_detect10", "n_E_screen", "n_E_detect10"), values):
            _fig(reg, f"s1.e4.screen.{name}.{column}", E4, screen, p,
                 lambda ctx, n=name, c=column: int(D.lineage(n)[c]), note=f"{column} of design_lineages.csv")


def _assoc(reg):
    """The donors that keep C4 out of lung, kidney and the 5' stratum (assoc.e4), J_d and its half (assoc.splits), and
    |T| and K of assoc.score_m."""
    lung = "lung (4 donors allow 3 distinct 2/2 splits)"
    _fig(reg, "s1.e4.lung.donors", E4, lung, "4", lambda ctx: lung_donors(),
         note="n_donors of the lung U row of design_universe.csv")
    _fig(reg, "s1.e4.lung.splits", E4, lung, "3", lambda ctx: distinct_splits(lung_donors()),
         note="the distinct unordered splits of the lung donors into halves of floor(D/2) and ceil(D/2)")
    for i, size in enumerate((lambda d: d // 2, lambda d: d - d // 2)):
        _fig(reg, f"s1.e4.lung.half_size.{i}", E4, lung, "2", lambda ctx, s=size: s(lung_donors()), occurrence=i,
             note="floor(D/2) and ceil(D/2) of the lung donors, the sizes of the halves of a split")
    _fig(reg, "s1.e4.kidney.donors", E4, "in kidney (1 donor)", "1", lambda ctx: D.universe_donors("kidney"),
         note="n_donors of the kidney U row of design_universe.csv")
    # the anchor's other 5 is the 5' of '5' QC cells'
    _fig(reg, "s1.e4.five_prime.donors", E4, "(5 donors with 5' QC cells, S1 value)", "5",
         lambda ctx: five_prime_donors(), occurrence=0,
         note="the immune donors with a 5p label block holding QC cells (design_blocks.csv)")
    j_d = ("the J_d = 20 immune 10x 3' analysis donors (donors with an eligible block in an analysis state; S1 value, "
           "design_blocks.csv)")
    _fig(reg, "s1.splits.j_d", SPLITS, j_d, "20", lambda ctx: int(D.c3_blocks("immune").donor.nunique()),
         note="the donors of the eligible immune 3p blocks of the analysis states")
    closed = "A half is closed once it holds ceil(J_d / 2) = 10 donors"
    _fig(reg, "s1.splits.half", SPLITS, closed, "10",
         lambda ctx: math.ceil(Fraction(int(D.c3_blocks("immune").donor.nunique()),
                                        int(ctx.numbers(SPLITS, None, closed)[0]))))
    t = "(T = the Lambert TFs in U: |T| = 785, S1 value, design_universe.csv)"
    _fig(reg, "s1.score_m.T", SCORE_M, t, "785", lambda ctx: D.universe()[1],
         note="n_tfs_10pct of the immune U row of design_universe.csv")
    k = "G_K^(h) = the top K = 40 |T| unordered pairs of S2^(h) (K = 31,400; the same K in both halves)"
    _fig(reg, "s1.score_m.K", SCORE_M, k, "31,400",
         lambda ctx: I.as_fraction(ctx.numbers(SCORE_M, None, k)[0]) * D.universe()[1],
         note="K = 40 |T|, |T| of the immune U row of design_universe.csv")


def _closure(reg):
    """df = floor(D_Kish) - 1 of motifs.closure_test, '7 at the S1 values' for arm A and for the application."""
    _fig(reg, "s1.closure_test.df.application", CLOSURE, CLOSURE_DF, "7",
         lambda ctx: kish_df(ctx, D.sub(ctx).groupby("donor").n_b.sum()),
         note="the donor shares of the C3 subsample of motifs.cells, as motifs.jackknife takes them")
    _fig(reg, "s1.closure_test.df.arm_a", CLOSURE, CLOSURE_DF, "7", lambda ctx: kish_df(ctx, arm_a_donor_cells(ctx)),
         note="the arm-A donor shares of sim.motifs_real_design_inputs (iv)")


def _motifs_methods(reg):
    """The arm-A jackknife of sim.motifs_methods: its simulated donors, and the df = floor(D_Kish) - 1 of the arm-A
    labels with its D_Kish, all of the arm-A composition of sim.motifs_real_design_inputs (iv)."""
    _fig(reg, "s1.motifs_methods.arm_a.donors", METHODS, "with B_fold = 10 over the 20 simulated donors", "20",
         lambda ctx: D.arm_a_count(ctx, "donor"),
         note="the donors with arm-A cells of sim.motifs_real_design_inputs (iv), those of every arm-A dataset")
    df = "df = floor(D_Kish) - 1 = 7 (D_Kish = 8.55 of the arm-A donor shares)"          # [1, 7, 8.55]
    _fig(reg, "s1.motifs_methods.arm_a.df", METHODS, df, "7",
         lambda ctx: kish_df(ctx, arm_a_donor_cells(ctx), METHODS, df),
         note="df = floor(D_Kish) - 1 of the arm-A donor shares of sim.motifs_real_design_inputs (iv)")
    _fig(reg, "s1.motifs_methods.arm_a.kish", METHODS, df, "8.55", lambda ctx: kish_exact(arm_a_donor_cells(ctx)),
         note="D_Kish of the arm-A donor shares of sim.motifs_real_design_inputs (iv), exact")


def _outputs(reg):
    """The rows of motifs_edge_properties.csv (motifs.outputs): the K edges of G_K of each of its scores in each C3
    dataset at the primary kappa, K = floor(kappa |T| + 1/2) (motifs.budget)."""
    rows = "for S1 and S2 at the primary kappa = 10, 35,300 rows"                          # [10, 35,300]

    def edge_rows(ctx) -> int:
        kappa = I.as_fraction(ctx.numbers(OUTPUTS, None, rows)[0])
        return len(EDGE_SCORES) * sum(D.half_up(kappa * D.universe(ds)[1]) for ds in C3_DATASETS)
    _fig(reg, "s1.motifs_outputs.edge_property_rows", OUTPUTS, rows, "35,300", edge_rows,
         note="the G_K edges of the scores S1 and S2 at the primary kappa in immune and lung, K = floor(kappa |T| + "
              "1/2) with |T| of their U rows of design_universe.csv (motifs.budget)")


def _c1_libraries_runs(reg):
    """The library and run values of sim.cond_compositional, sim.cond_metrics and sim.cond_run."""
    q = "(S1 values q25 / q75: plasma cell 0.431 / 0.715; B cell 0.320 / 0.416)"
    for state, values in (("plasma cell", ("0.431", "0.715")), ("B cell", ("0.320", "0.416"))):
        for column, p in zip(("nonlibrary_fraction_q25", "nonlibrary_fraction_q75"), values):
            _fig(reg, f"s1.compositional.{state.replace(' ', '_')}.{column[-3:]}", COMPOSITIONAL, q, p,
                 lambda ctx, s=state, c=column: float(D.library_row("immune", "3p", s)[c]),
                 note="the immune 3p row of design_libraries.csv")
    depth = "(the state depths of factor (ii) of sim.cond_s1; S1 values 10,543 and 3,074)"
    for fid, p, pick in (("largest", "10,543", max), ("smallest", "3,074", min)):
        _fig(reg, f"s1.cond_metrics.depth_{fid}", COND_METRICS, depth, p,
             lambda ctx, f=pick: float(f(D.library_rows().lib_decontx_nondom_median)),
             note="lib_decontx_nondom_median over the immune 3p regime-eligible rows of design_libraries.csv")
    runs = "S1 values: 494 blocks, quartiles 0.521 / 0.612 / 0.773 by linear interpolation"
    _fig(reg, "s1.cond_run.blocks", COND_RUN, runs, "494", lambda ctx: len(run_shares(ctx)),
         note="the immune 3p label blocks of the analysis states with in-cap cells in >= 2 runs (design_runs.csv)")
    for i, (p, quart) in enumerate(zip(("0.521", "0.612", "0.773"), QUARTILES)):
        _fig(reg, f"s1.cond_run.quartile.{i}", COND_RUN, runs, p,
             lambda ctx, u=quart: quantile_linear(run_shares(ctx), u),
             note="the quartile of the largest-run shares, by linear interpolation between order statistics")


def _c1_placebos(reg):
    """The donor clusters, df factors, donor splits and coin draws of cond.placebo_reporting and the run-split blocks
    and label vectors of cond.placebo_run_split."""
    pool = "(S1 value 17 donor clusters, factor 0.855)"
    _fig(reg, "s1.placebo.run_split.pool", REPORTING, pool, "17", lambda ctx: run_split_donors(ctx)[0],
         note="the donors of the run-split blocks (entries_design.run_split_blocks)")
    _fig(reg, "s1.placebo.run_split.pool_factor", REPORTING, pool, "0.855",
         lambda ctx: I.kg_df_factor(run_split_donors(ctx)[0]), note="(z_0.975 / t_(0.975, C - 1))^2 at the pool's C")
    states = "(S1 values 5 to 15 donors per state, factors 0.498 to 0.835)"

    def per_state(ctx) -> tuple[int, int]:
        n = run_split_donors(ctx)[1].values()
        return min(n), max(n)
    _fig(reg, "s1.placebo.run_split.states", REPORTING, states, ("5", "15"), per_state, kind="range",
         note="the fewest and the most donors of a state's run-split blocks")
    _fig(reg, "s1.placebo.run_split.state_factors", REPORTING, states, ("0.498", "0.835"),
         lambda ctx: tuple(I.kg_df_factor(c) for c in per_state(ctx)), kind="range",
         note="the df factors at the fewest and at the most donors per state")
    donor = "(at least 35 distinct splits in a state with 8 donors; S1 minimum 126)"

    def fewest_splits(ctx) -> int:
        least = int(ctx.numbers(DONOR_SPLIT, None, DONOR_SPLIT_MIN)[0])
        return min(distinct_splits(j) for j in c3_donors_per_state().values() if j >= least)
    _fig(reg, "s1.placebo.donor_split.fewest", REPORTING, donor, "126", fewest_splits,
         note="the fewest distinct donor splits over the analysis states with enough donors for the donor split")
    coin = "(200 draws per state, or the enumerated vectors of a state with at most 8 blocks; S1 minimum 32)"
    _fig(reg, "s1.placebo.run_split.fewest_draws", REPORTING, coin, "32",
         lambda ctx: min(coin_draws(ctx, int(b)) for b in D.run_split_blocks(ctx).groupby("state").size()),
         note="the fewest coin draws of the M2 run-split test over the states")
    named = "S1 values: mast cell 6 blocks, 32 vectors; mature NK T cell 7 blocks, 64 vectors"
    for state, blocks, vectors in (("mast cell", "6", "32"), ("mature NK T cell", "7", "64")):
        sid = state.replace(" ", "_")
        _fig(reg, f"s1.run_split.{sid}.blocks", RUN_SPLIT, named, blocks,
             lambda ctx, s=state: run_split_blocks_of(ctx, s))
        _fig(reg, f"s1.run_split.{sid}.vectors", RUN_SPLIT, named, vectors,
             lambda ctx, s=state: coin_draws(ctx, run_split_blocks_of(ctx, s)))


def _lung(reg):
    """The lung donors of cond.lung and the smallest p of the exact sign-flip test over them."""
    for fid, anchor in (("eligibility", "(cond.eligibility, all 4 donors)"),
                        ("replication", "is significant in >= 3 of the 4 donors")):
        _fig(reg, f"s1.lung.donors.{fid}", LUNG, anchor, "4", lambda ctx: lung_donors(),
             note="n_donors of the lung U row of design_universe.csv")
    flip = "(with 4 donors the exact sign-flip test's minimum two-sided p is 2^(1-4) = 0.125"
    for i, fid in enumerate(("sign_flip", "sign_flip.exponent")):
        _fig(reg, f"s1.lung.donors.{fid}", LUNG, flip, "4", lambda ctx: lung_donors(), occurrence=i)
    _fig(reg, "s1.lung.sign_flip.p", LUNG, flip, "0.125", lambda ctx: Fraction(2, 2 ** lung_donors()),
         note="the observed sign pattern and its mirror image of the 2^D equally likely ones")


def _c2(reg):
    """n_O, plasmode_spearman, and N_L and the mimic's donor halves of AT2_AT1 (design_lineages.csv)."""
    n_o = ("(n_O = 3,052 for B_plasma, 3,050 for mono_macro and 3,270 for AT2_AT1; S1 values, "
           "design_lineages.csv)")
    for name, p in zip(D.LINEAGES, ("3,052", "3,050", "3,270")):
        _fig(reg, f"s1.leadlag_dgp.n_O.{name}", LEADLAG_DGP, n_o, p, lambda ctx, n=name: int(D.lineage(n).n_O))
    spearman = ("plasmode_spearman (0.858 / 0.931 / 0.247 for B_plasma / mono_macro / AT2_AT1; S1 values, "
                "design_lineages.csv)")
    for name, p in zip(D.LINEAGES, ("0.858", "0.931", "0.247")):
        _fig(reg, f"s1.plasmode.spearman.{name}", PLASMODE, spearman, p,
             lambda ctx, n=name: float(D.lineage(n).plasmode_spearman))
    tier2 = "mimic_AT2_AT1: n = N_L = 2,794 (S1 value, design_lineages.csv), all 6 distinct donor halves"
    _fig(reg, "s1.tier2.n_l", TIER2, tier2, "2,794", lambda ctx: finite_dpt_cells("AT2_AT1"),
         note="N_L = n_cells - n_lib_O_excluded - n_nonfinite of design_lineages.csv, the lineage cells with a finite "
              "full-data DPT (sim.leadlag_inputs)")

    def halves(ctx) -> int:
        """The donor halves of mimic_AT2_AT1: all distinct balanced halves of its D_L donors while fewer than S_sim
        exist, else S_sim."""
        n = balanced_halves(int(D.lineage("AT2_AT1").n_donors))
        s_sim = int(ctx.numbers(MODES, None, S_SIM)[0])
        return n if n < s_sim else s_sim
    _fig(reg, "s1.tier2.donor_halves", TIER2, tier2, "6", halves,
         note="the distinct donor-balanced halves of AT2_AT1's D_L donors (n_donors of design_lineages.csv)")
