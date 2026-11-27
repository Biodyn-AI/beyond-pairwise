"""Decision-log rows of the code of component C2, written after the F1 freeze (part of module ``after_f1``).

The rows record, under the procedure of row ``proc_after_f1`` (module ``after_f1``), what the C2 code does with the
F1 keys (``PRESPECIFIED`` of ``sagmb.common``): the curves, statistics, half-sample procedures, naive methods,
matched sets, global test and size formula (``sagmb.leadlag``), and the simulator with its design, inputs,
generator, truths, replicate analysis, tables, rules and command line (``sagmb.sim.leadlag``).  Two lists of tuples
``(id, status, item, note)``:

* ``INTERPRETATIONS`` (ids ``int_c2_``): one row per choice that can change a simulated number, a table value, a
  label or what a rule reads, where a key allows more than one meaning or is silent.  The item names the key
  (``section.key``), the words that are read, the meaning that the code gives them and the alternative that was not
  taken; the note says what the choice can change.  Choices on one sentence are one row.  The settings that fix only
  which random draw is which (stream tokens, the order of the draws within a stream) are rows
  ``int_c2_streams_1`` and ``int_c2_streams_2``.  Some rows state a consequence of a key applied as written that a
  reader of the tables needs (rows ``int_c2_sim_m10_1``, ``int_c2_ofat_2`` and ``int_c2_truth_9``).
* ``DEVIATIONS`` (ids ``dev_c2_``): the sentences of the keys that the C2 code does not follow.  Two are parts of
  the simulation that are not built in this round (rows ``dev_c2_plasmode`` and ``dev_c2_tier2``); the others are
  the sentences that prescribe how the process is enforced by code, which point (2) of ``proc_after_f1`` leaves
  out, grouped by key, a name that the label grammar does not take (row ``dev_c2_m10_cell_names``), two numerical
  procedures (rows ``dev_c2_exact_expectations`` and ``dev_c2_reversal_test``), the tables that are added to those
  of the keys (row ``dev_c2_tables``) and the form of the inputs table (row ``dev_c2_inputs_table``).

Choices that cannot change a number, a table or a claim (names, record and table layouts, file formats, the
organisation of the code, numerical routes that agree to rounding error), and choices that concern the application
alone (the pooled interval over lineages, the half-rise sensitivity of the controls, the reporting of the matching),
are not rows: they are documented in the docstrings of the modules.  No row states a result of a simulation, and
none states a quantity measured on a trial dataset; the design quantities that a row states (counts of genes and
pairs, shares, values of kappa) are those of the real-design inputs and of the calibration, which read one-gene and
design quantities only.  Every row is dated ``DATE`` and was written before the C2 simulation run started; what was
run before that date (timing-only datasets, a trial of the commands in a scratch folder) is stated in row
``dev_c2_run_rules``.

    python -m sagmb.decisions write after_f1
"""
from __future__ import annotations

DATE = "2026-11-27"

INTERPRETATIONS = [
    # leadlag/curves.py, leadlag/theta.py: curves, classes, orientation and the screen
    ("int_c2_curves_1", "module_design",
     "leadlag.curves, 'A gene whose curve has zero variance over the u_g of a Lambda is not evaluable at that Lambda "
     "on that run', with leadlag.m7, 'theta_h is undefined when a curve of the pair has zero grid variance on the "
     "half': zero variance means that the 101 values at the u_g are exactly equal, without a tolerance; the curve of a "
     "gene without variation over the run's cells is set to its constant exactly, so such a gene is caught at every "
     "window; a correlation at a lag is also undefined when one of its two series of 101 lattice values is constant or "
     "holds a value that is not finite, and the asymmetry, theta_P, theta_S and the peak lag of the pair are then "
     "undefined on that run, while rho_P(0) and the orientation are given when the grid values vary "
     "(leadlag/curves.py, curve_variance; leadlag/theta.py, pair_statistics). Not taken: a tolerance on the variance, "
     "or the asymmetry over the lags that are defined.",
     "can change, in rare cases, which pairs are undefined on a half and so count against S' of leadlag.m7; it needs a "
     "curve that is exactly constant on one set of 101 lattice points; written before the C2 simulation run started"),
    ("int_c2_half_rise_position_1", "module_design",
     "leadlag.half_rise_position, 'q = inf{u: (m(u) - m(0)) / (m(1) - m(0)) >= 1/2} of the gene's donor-adjusted grid "
     "curve', with leadlag.curves, 'A gene's grid curve in leadlag.monotonicity_class, leadlag.half_rise_position and "
     "leadlag.matching is m on the 2,001-point lattice of [0, 1]': the infimum runs over the 2,001 lattice points, so "
     "q is the first lattice point whose ratio reaches 1/2, a multiple of 0.0005; a falling curve takes the same rule "
     "(half of its fall), and a curve that crosses the level and falls back keeps its first crossing; q is undefined "
     "when m(1) = m(0) exactly (leadlag/curves.py, half_rise_position). Not taken: the crossing of the linear "
     "interpolant between two lattice points.",
     "can change q by less than 0.0005 and Delta_half by less than 0.001; Delta_half is then a multiple of 0.0005 and "
     "exact ties of q between genes occur, which the bins of q in leadlag.matching break by gene id; written before "
     "the C2 simulation run started"),
    ("int_c2_monotonicity_class_1", "module_design",
     "leadlag.monotonicity_class, 'the larger of the isotonic R2 of the gene's donor-adjusted grid curve under "
     "increasing and decreasing fits', with leadlag.matching, 'a gene with |m(1) - m(0)| < 0.5 (max m - min m) over "
     "the lattice gets the category 'no net change'': the isotonic fit is the least-squares fit (pool adjacent "
     "violators) of the 2,001 lattice values with equal weights, and R2 = 1 - RSS / sum (m - mean m)^2 over the "
     "lattice; a flat curve, one whose range is at most 1e-12 times its largest absolute value or that holds a value "
     "that is not finite, has no isotonic R2, the class 'undefined', which is neither monotone nor landmark, no q and "
     "the category 'no net change' (leadlag/curves.py, isotonic_r2, monotonicity_class, flat, net_change). Not taken: "
     "weights by the density of the cells, the squared correlation of curve and fit, or the literal rules for a flat "
     "curve, under which it is 'landmark' and has a net change.",
     "can change the class of a gene near 0.90 if read otherwise, and the truth class of a pair with a constant truth "
     "curve (M_flat where the library law does not depend on u*), which reads 'undefined' and not 'landmark'; an "
     "estimated curve is flat only for a constant gene, which fails the screen; written before the C2 simulation run "
     "started"),
    ("int_c2_theta_p_1", "module_design",
     "leadlag.theta_p, 's = sign(rho_P(0)) of the pair's own full-data curves' and 'The same s is used on every half "
     "and every resample', with leadlag.grid_lags, whose grid u_g depends on Lambda: a pair has one orientation per "
     "window and curve variant, the sign of rho_P(0) over the 101 grid points of that window on the full-data curves "
     "of the run at its own bandwidth and adjustment (each mode; donor-adjusted or unadjusted; h = 0.025, 0.05 or "
     "0.10; a placebo ordering), +1 at exactly 0; that orientation is carried to every half, shuffle, surrogate and "
     "weighted resample of the same run and window, also to theta_S and to the peak lag; a pair whose full-data "
     "rho_P(0) is undefined has no value on any half (leadlag/theta.py, orientation, pair_statistics_windows; "
     "leadlag/pipeline.py, run_statistics; sim/leadlag/replicate_core.py). Not taken: one orientation per pair from "
     "the grid of the default window, or the orientation of the h = 0.05 curves at every bandwidth.",
     "can change the sign of the estimate, and with it the oriented truth s_hat A* that an interval is judged against, "
     "for a pair whose rho_P(0) changes sign between windows, bandwidths or curve variants; no two-sided p-value; "
     "written before the C2 simulation run started"),
    ("int_c2_evaluability_screen_1", "module_design",
     "leadlag.evaluability_screen, 'both genes of a pair pass, on the lineage cells', with sim.leadlag_methods, 'every "
     "simulated pair gets its leadlag.evaluability_screen outcome on the dataset's own u (on u* in the oracle mode): "
     "both genes detected in >= 10% of the cells and R2_t >= 0.01 (leadlag.temporal_r2)': detection is counted in "
     "whole numbers over all n cells of the dataset, with or without a u (over the cells of a half when the ordering "
     "is that of a half); R2_t is the donor-adjusted R2 at h = 0.05 over the cells with a u of that ordering, whatever "
     "the bandwidth and the adjustment of the curves in use, so an unadjusted run and a run at h = 0.025 or 0.10 take "
     "the screen of the adjusted fit at h = 0.05; a pair has one outcome per mode, per library in ofat9 and along a "
     "placebo ordering; an R2_t that is undefined fails (leadlag/curves.py, evaluable; leadlag/pipeline.py, "
     "run_statistics). Not taken: detection over the cells with a u, or the R2 of the curve variant in use.",
     "can change which pairs are screened in a dataset in which the DPT left cells out and in the unadjusted and "
     "bandwidth variants, hence the screened rows of every table and the pairs that sim.switch_register entries 5 and "
     "6 read; written before the C2 simulation run started"),
    ("int_c2_theta_s_1", "module_design",
     "leadlag.theta_s, 'It is reported for landmark pairs only, i.e. pairs whose TF is of landmark class "
     "(leadlag.monotonicity_class on the full-data lattice curve, leadlag.curves)', with leadlag.secondary_estimands, "
     "'for pairs with both genes of monotone class', and leadlag.theta_s_rule, 'the estimated class, as the "
     "application selects its landmark pairs': the classes are those of the full-data lattice curves of the run, "
     "estimated once per dataset and mode; M8 has an estimate for the pairs whose TF is of landmark class and computes "
     "theta_S on the halves for those pairs only; M9 has an estimate for the pairs with both classes monotone, and on "
     "a half Delta_half is q_Y - q_X of the half's own curves whatever their classes on the half, undefined only where "
     "a q is; a TF with a flat full-data curve is in neither set; in the core and one-factor records theta_S and "
     "Delta_half are computed for every pair, with a flag for the pairs that the application would report, and the "
     "tables read the flagged pairs only (leadlag/pipeline.py, half_statistics, half_inference; "
     "sim/leadlag/replicate_core.py; sim/leadlag/tables.py). Not taken: classes estimated again on each half, a half "
     "being undefined when a class changes.",
     "can change S' and V of M8 and M9 for the pairs near the threshold 0.90, and the pairs of the landmark pool that "
     "sim.switch_register entry 6 reads; written before the C2 simulation run started"),
    # leadlag/halfsample.py, leadlag/pipeline.py: the half-sample procedures M7, M7c, M8 and M9
    ("int_c2_m7_1", "module_design",
     "leadlag.m7, 'for a donor half holding D_h of the D donors r_h = D_h/(D - D_h)' and 'for a cell half (M7c), which "
     "holds about half of every donor's cells, r_h = n_h/(n - n_h), with n_h its cells and n the run's cells': D "
     "counts the donors that the half design splits, the donors with a cell in the dataset; n_h is the number of cells "
     "that the design puts into the half and n the number of cells that it splits, all cells of the dataset, whether "
     "or not a cell has a finite pseudotime in the half's own run; theta_bar is the unweighted mean of the finite half "
     "estimates and the divisor of V is S' (leadlag/halfsample.py, half_factor, half_variance; leadlag/pipeline.py, "
     "donor_halves, cell_halves). Not taken: n_h and n counted over the cells with a finite pseudotime in the half's "
     "own run.",
     "can change V of M7c by the ratio of two factors that are each within a cell or two of 1; the M7c rows are "
     "descriptive and never called; no row of M7 on donor halves changes unless a donor has no cell with a finite "
     "pseudotime; written before the C2 simulation run started"),
    ("int_c2_m7_2", "module_design",
     "leadlag.m7, 't with df = D_Kish - 1, where D_Kish = (sum_d n_d)^2 / sum_d n_d^2 over the lineage's donors and "
     "n_d = the donor's lineage cells with a finite full-data DPT' and 'df is floored at 1', with sim.leadlag_methods, "
     "'M7 with the t reference at df = D_Kish - 1, plus comparators t_{D-1}, the Satterthwaite df (sum n_d^2)^2 / sum "
     "n_d^4 - 1 and the normal reference': each simulated dataset has its own D_Kish, from its cells per donor with a "
     "u in the full-data ordering of the block (the cells with a finite DPT in the gene-split mode; every cell in the "
     "oracle mode and on the two-group placebo), and the df is that real number less 1, not rounded; donor halves and "
     "cell halves take the same df; the D of the comparator is the number of donors with such a cell; the floor of 1 "
     "is applied to every t reference, the comparators included; the comparator references are columns of the M7 rows "
     "on donor halves, and M7c, M8 and M9 are written under the reference of the method only (leadlag/halfsample.py, "
     "reference_df, kish_df; leadlag/pipeline.py, reference_df; sim/leadlag/replicate_mimic.py). Not taken: the df "
     "that the key prints for the lineage (7.07 for B_plasma) in every simulated dataset, a D_Kish floored to a whole "
     "number as in motifs.jackknife, or comparator df without a floor.",
     "can change every M7, M7c, M8 and M9 interval and p-value through the df (in the second or third digit between "
     "the modes of a dataset whose DPT left cells out), among them the non-coverage that sim.switch_register entries 5 "
     "and 6 read; the floor binds for a comparator only when one donor holds most cells, which the donor counts of the "
     "two mimic lineages exclude (a Satterthwaite df of at least 3.10 for B_plasma and 2.08 for mono_macro); written "
     "before the C2 simulation run started"),
    ("int_c2_m7_3", "module_design",
     "leadlag.m7, 'theta_h is undefined when a curve of the pair has zero grid variance on the half' and 'S being the "
     "number of stored halves of the kind in use (leadlag.half_samples)', silent on a half without an ordering: a half "
     "whose DPT run gives no ordering (no root-state cell, too few cells or highly variable genes, no usable diffusion "
     "component), raises an arithmetic, value or run-time error, leaves fewer than 3 cells with a u or cannot be "
     "fitted stays among the S halves; every pair is undefined on it and it counts against S'; the smallest S' that is "
     "estimable is the smallest whole number >= 0.9 S (90 of 100 halves; 6 of 6); a pair whose finite half estimates "
     "are all equal has V = 0, and is not estimable when its estimate is 0 and has p = 0 otherwise; the halves with a "
     "failure are counted per dataset; the sensitivity of leadlag.m7 without AUC-flagged halves is not run in the "
     "simulation, where the flagged halves are counted (leadlag/halfsample.py, min_finite_halves, infer; "
     "leadlag/pipeline.py, half_statistics; sim/leadlag/replicate_mimic.py). Not taken: a failed half dropped from S, "
     "or the dataset recorded as a failure.",
     "can change which pairs are 'not estimable' in a dataset with a failed half: S' of every pair falls by one for "
     "each, so with 11 failed halves of 100 no pair of the dataset is estimable and every screened pair counts as not "
     "covered in sim.switch_register entries 5 and 6; an error of the code that raises one of these errors inside a "
     "half would show as failed halves in sim_leadlag_diagnostics.csv and not stop the run; written before the C2 "
     "simulation run started"),
    ("int_c2_m7_4", "module_design",
     "leadlag.m7, 'is 'not estimable' and gets no call', with leadlag.m7_calls_rule, 'A pair that is not estimable "
     "(leadlag.m7) counts as non-covered, and the rates without such pairs are reported next to the rule's rates', and "
     "sim.leadlag_metrics, 'the pooled rejection rates of the null theta = theta_true (oriented, sim.leadlag_truth) at "
     "levels 0.005 and 0.001': a pair that is not estimable is a decided row without limits and p-values; it counts as "
     "not covered at the 95% level, in the summary tables as in the rules, and as no rejection of theta = 0; in the "
     "rows of the rejection of the truth at 0.005 and 0.001 it counts as an event as well, so that the three levels "
     "are nested; the number of such pairs is a column, and the rates without them stand in the outcomes of the rules "
     "(sim/leadlag/replicate_mimic.py; sim/leadlag/tables.py; sim/leadlag/rules.py). Not taken: such a pair left out "
     "of the rates of the summary tables, or counted as no rejection of the truth at the two smaller levels, as its "
     "record holds it.",
     "can change the non-coverage and the rejection rates of the truth in the summary tables wherever pairs are not "
     "estimable; the rule inputs are as the keys state; written before the C2 simulation run started"),
    ("int_c2_alpha_1", "module_design",
     "shared.alpha with shared.p_value_empirical and sim.leadlag_methods, 'tests are two-sided at alpha = 0.05 unless "
     "stated, and p-values of null draws are (1 + b)/(B + 1)', which do not say whether a test rejects at p <= alpha "
     "or at p < alpha: every test of C2 rejects when p <= 0.05, as rows int_c1_alpha_1 and int_c3_alpha_1 read the "
     "tests of C1 and C3: the null draws of M1, M2, M3, M4, M5, M5z, M11 and M13 (with B = 200 a test rejects when at "
     "most 9 draws reach the statistic, a level of 10/201), the t tests of M7, M8 and M9, where the coverage of a "
     "value and the test of that value are complements by construction, and M10 with sequential stopping at h = 20, "
     "which rejects at 0.05 exactly when the 20th exceedance has not come by draw 399 and at 0.025 when not by draw "
     "799; a draw that is not finite is left out of b and of B (leadlag/naive.py, empirical_p; leadlag/halfsample.py, "
     "infer; leadlag/m10.py, sequential_p, decide). Not taken: p < 0.05, under which a stopped test with p = 20/400 "
     "would not reject.",
     "can change every Monte Carlo size and power of C2, among them the M10 decisions that sim.switch_register entry 4 "
     "reads; written before the C2 simulation run started"),
    # leadlag/naive.py, leadlag/resid.py: the naive and diagnostic methods
    ("int_c2_naive_methods_1", "module_design",
     "leadlag.naive_methods, 'DPT scaled to [0, 1]', 'a cell-level shuffle of the ordering with B = 500 (the legacy B; "
     "200 in simulation); a one-sided 'TF leads' p with BH within the lineage, and the two-sided p' and 'M2: M1 on the "
     "velocity proxy Delta S_2 b', with sim.leadlag_pseudotime_modes, 'The DPT-scale methods (M1, M2) use tau as the "
     "DPT time': the formulas of the legacy code are followed where the key repeats them or is silent, and the key "
     "where it adds to them; the time is tau in the oracle mode and, in the gene-split mode, the DPT of the full-data "
     "run divided by its largest finite value, a cell without a finite DPT being in no bin; the reference sign is +1 "
     "for every simulated pair; every pair is analysed, also one that the legacy code would skip for a largest bin "
     "mean below 0.01; the two-sided p counts the draws with |D*| >= |D|; one permutation of the cells per draw serves "
     "all pairs of the dataset, where the legacy code draws one per pair; M2 is the score of the two velocity proxies "
     "(the gradient of the bin means smoothed with a Gaussian of sd 2 bins) with the two p-values of M1; the one-sided "
     "decision of the simulation is p <= 0.05 without BH, one test per pair and dataset (leadlag/naive.py, m1, m2; "
     "sim/leadlag/replicate_core.py). Not taken: u in place of the DPT-scale time, the legacy score of the TF's proxy "
     "against the target's level, or BH over the pairs of a dataset.",
     "can change the M1 and M2 rows of the core and one-factor tables, which no rule reads; the dependence between the "
     "pairs of a dataset through the common permutations is the clustering that the pooled interval of "
     "shared.mc_interval treats by dataset; written before the C2 simulation run started"),
    ("int_c2_naive_methods_2", "module_design",
     "leadlag.naive_methods, 'M4: circular shift of the target's lattice curve on [0, 1] by k ~ U{Lambda + 0.01, ..., "
     "1 - Lambda - 0.01} (in lattice steps); B = 500': the lattice points 0 to 0.9995 are one period of 2,000 points, "
     "the shifted curve is y(u - k/2000 mod 1) and the point 1 takes the value of the point 0; k is uniform over the "
     "whole numbers from 2000 (Lambda + 0.01) to 2000 (1 - Lambda - 0.01), one k per pair and draw, and each window "
     "has its own draws; the TF's curve is kept, theta_P carries the orientation of the data and the p-value is "
     "two-sided; B = 200 in the simulation, as sim.leadlag_methods states (leadlag/naive.py, m4, circular_shift). Not "
     "taken: one k per draw for all pairs, the 2,001 lattice points as the period, or shifts shared between windows.",
     "can change the M4 rows of the core table, which no rule reads; written before the C2 simulation run started"),
    ("int_c2_naive_methods_3", "module_design",
     "leadlag.naive_methods, 'M5 (IAAFT): simulation only', with sim.leadlag_methods, which lists 'M5 IAAFT' with B = "
     "200 for the core only; neither gives an algorithm: the surrogates are made of the target's lattice curve on the "
     "2,000-point period; each starts from a random shuffle of the values and alternates two steps, the amplitude "
     "spectrum of the curve with the phases kept and then the values of the curve in the same rank order, until its "
     "rank order no longer changes or 100 iterations are reached; the rank step is last, so a surrogate is a "
     "permutation of the curve's values with an approximate spectrum; the point 1 takes the value of the point 0; one "
     "set of B surrogates per pair serves the three windows; the TF's curve is kept, theta_P carries the orientation "
     "of the data and the p-value is two-sided (leadlag/naive.py, iaaft, m5). Not taken: fewer iterations, a start "
     "from random phases, or the spectrum step last.",
     "can change the M5 rows of the core table, which no rule reads: a fixed point is seldom reached on smooth curves, "
     "so the cap of 100 is in practice the number of iterations, and a smaller cap would give a narrower null; written "
     "before the C2 simulation run started"),
    ("int_c2_naive_methods_4", "module_design",
     "leadlag.naive_methods, 'M5z: zero-cross-phase surrogate of the two grid curves; B = 500', which gives no "
     "algorithm: both lattice curves on the 2,000-point period lose their means and are Fourier transformed; a "
     "surrogate gives both the same uniform random phase at each frequency, keeps both amplitude spectra and adds pi "
     "to the phase of the target where the co-spectrum of the data is negative; at the Nyquist frequency the common "
     "phase is 0 or pi with probability 1/2 each; the means are added back and the point 1 takes the value of the "
     "point 0; the phases are drawn per pair and the three windows share the surrogates; the p-value is two-sided; B = "
     "200 in the simulation (leadlag/naive.py, m5z, zero_phase_surrogates). Not taken: the phase of the target also "
     "shifted where the co-spectrum is exactly 0, or one set of phases per draw for all pairs.",
     "can change the M5z rows of the core table, which no rule reads; written before the C2 simulation run started"),
    ("int_c2_naive_methods_5", "module_design",
     "leadlag.naive_methods, 'M6: Poisson(1) cell weights with the pseudotime fixed; B = 200; percentile interval and "
     "V_M6', with sim.leadlag_methods, 'theta_S and Delta_half with M6 intervals' and 'also M6 (for V_M7/V_M6)': the "
     "weights enter the bin weights of the smoother, the bin and donor sums, the donor totals of the backfitting and "
     "of its centring, and the R2, so that whole-number weights give exactly the fit on replicated cells; a bin whose "
     "cells all have weight 0 is an empty bin; the bins, the orientation and the classes are those of the data without "
     "weights; V_M6 is the variance of the B draws of theta_P with divisor B - 1, and the interval is the 2.5% and "
     "97.5% percentiles by linear interpolation between order statistics, the rule of every percentile interval of C2; "
     "the same for theta_S and for Delta_half = q_Y - q_X of each draw's curves; in the first 100 datasets of a mimic "
     "design M6 gives theta_P only, the key naming it there for the ratio of variances (leadlag/curves.py, "
     "Run.reweight; leadlag/naive.py, m6; sim/leadlag/replicate_mimic.py). Not taken: weights in the sums only with "
     "unweighted donor totals in the centring, the class estimated again on every draw, a studentised interval, or M6 "
     "intervals of theta_S and Delta_half in the mimic designs.",
     "can change every M6 draw and with it the M6 intervals, V_M6, the ratio V_M7 / V_M6 and the related-curves "
     "prediction of leadlag.size_formula; no rule reads them; written before the C2 simulation run started"),
    ("int_c2_naive_methods_6", "module_design",
     "leadlag.naive_methods, 'the maximum over lags l in {round(i n / 100): i = 0, 1, ..., 100 Lambda} cells (round "
     "half up) of the Pearson correlation of the TF's values at ordered positions 1..n-l with the target's at l+1..n; "
     "null: B = 200 permutations of the target's values over cells; one-sided for the TF-leading direction': the n "
     "cells with a u are ordered by u, ties by cell position; the values are those of x without donor adjustment; the "
     "correlation enters without an absolute value and without the orientation s, so a pair with a negative "
     "correlation at every lag has a small statistic; p = (1 + #{stat* >= stat}) / (B + 1); one permutation per draw "
     "serves every target, and the lag sets of the three windows are nested, so one set of permutations serves them; "
     "the statistic is undefined when a side has no variation at one of its lags (leadlag/naive.py, m13, leap_lags). "
     "Not taken: the largest absolute correlation, or s times the correlation.",
     "can change the M13 rows of the core table (its power for pairs with a negative association), which no rule "
     "reads; written before the C2 simulation run started"),
    ("int_c2_secondary_estimands_1", "module_design",
     "leadlag.secondary_estimands, 'the Pearson correlation of the cell residuals x_i - m_X(u_i) - alpha_X,d(i) and "
     "y_i - m_Y(u_i) - alpha_Y,d(i) (full-data curves), after each is regressed on log lib_decontx_nondom with an "
     "intercept. Its interval is the percentile interval of a donor-cluster bootstrap', with sim.leadlag_methods, 'M12 "
     "(donor-cluster bootstrap from donor-level sufficient statistics with the full-data curves fixed, B = 200)': the "
     "residual of a cell is x minus the curve at the centre of the cell's bin and its donor effect, the fitted value "
     "of the backfitting; each residual is regressed by least squares on (1, log lib) over the run's cells, with the "
     "simulated library of the analysis; a resample draws D donors with replacement from the D donors of the run, a "
     "donor drawn twice counting twice; a run with fewer than two donors has no such bootstrap, every resample being "
     "the data, so M12 then gives the estimate without an interval and its row has the status 'untestable'; the "
     "curves, the donor effects and so the residuals are those of the data, and the regression on log lib is fitted "
     "again on each resample (leadlag/resid.py, r_res, m12). Not taken: the curve at the cell's own u, a regression "
     "that also holds the donor, or the regression on log lib fixed at its full-data fit.",
     "can change r_res and the M12 interval slightly; the r_res rows are diagnostic and no rule reads them; M12 runs "
     "in the core designs only, which have 8 donors, so the rule for fewer than two donors is reached by no planned "
     "dataset; written before the C2 simulation run started"),
    ("int_c2_secondary_estimands_2", "module_design",
     "leadlag.secondary_estimands, 'Y's residuals permuted within each (u decile x donor) cell' and 'It gives the null "
     "of r_res and of theta_P without within-cell coupling': the u decile of a cell is that of its bin of u (40 of the "
     "400 bins per decile); one permutation within the strata per draw serves all targets; y* is then a dataset of its "
     "own, whose curve and donor effects are fitted again on the run; r_res* is the r_res of X, with its residual from "
     "the fit on the data, and y*, with its residual from its own fit; theta_P* is theta_P of the lattice curve of X "
     "on the data and that of y*, with the orientation of the data; each has a two-sided p = (1 + #{|stat*| >= "
     "|stat|}) / (B + 1); in the simulation M11 runs on every pair of the core with B = 200 (leadlag/resid.py, m11, "
     "strata). Not taken: r_res* of the permuted residuals without a new fit of y*.",
     "can change the null of r_res slightly and the M11 rows of the core table, which no rule reads; written before "
     "the C2 simulation run started"),
    # leadlag/matching.py, leadlag/m10.py: matched sets, decoys and the global test
    ("int_c2_matching_1", "module_design",
     "leadlag.matching, 'Deciles (quintiles, terciles) are cut by ordinal rank over this set, ties by Ensembl id': the "
     "ordinal rank of a variable is the position 0 to N - 1 in the order by value and then gene id over the whole "
     "reference set, TFs included, and the bin of k quantiles is (k x rank) // N for k = 10, 5 and 3, so that bins "
     "differ in size by at most one gene, the rule by which the pseudotime stage cut its deciles; the id of a "
     "simulated gene is the letter g and its position among the evaluated genes in five digits (TFs, then targets, "
     "then pool genes), so ties go to the lower position (leadlag/matching.py, ordinal_rank, quantile_bin; "
     "sim/leadlag/replicate_m10.py). Not taken: ceil(k (rank + 1) / N) - 1, or cut points at quantiles of the values, "
     "under which tied genes share a bin.",
     "can change which genes at the border of a bin share a cell of the ladder, hence some matched sets and through "
     "them T and the M10 decisions of single datasets; no law of the test; written before the C2 simulation run "
     "started"),
    ("int_c2_matching_2", "module_design",
     "leadlag.matching, 'level 0: the joint bin of detection decile, mean decile, R2_t decile and monotonicity class "
     "(decoys: also the half-rise bin)', 'level 1: the same with quintiles', 'level 2: the same with terciles' and "
     "'the others get the decile of q (leadlag.half_rise_position) among the reference-set genes with a net change': "
     "the half-rise bin of a decoy is coarsened with the other variables, the decile, the quintile and the tercile of "
     "q at levels 0, 1 and 2, each cut by ordinal rank over the reference-set genes with a net change; 'no net change' "
     "stays one category at every level (leadlag/matching.py, reference_bins, level_codes). Not taken: the decile of q "
     "kept at levels 1 and 2.",
     "can change the decoys of the TFs that are matched at levels 1 and 2, and through them T and the M10 decisions; "
     "written before the C2 simulation run started"),
    ("int_c2_matching_3", "module_design",
     "leadlag.matching, 'level 3: the monotonicity class (decoys: also the half-rise category), with the m (r) genes "
     "nearest in L1 distance of percentile ranks (ties by Ensembl id)' and 'a target or TF with fewer pool genes uses "
     "all of them (m_g < m, r_a < r)': the candidates of a target are the pool genes of its class, and those of a TF "
     "the pool genes of its class and of its two-valued category, net change or none; the distance is the sum over "
     "detection, mean and R2_t of the absolute difference of ordinal ranks, and the half-rise position is no term of "
     "it, for controls or decoys; level 3 takes no draw; 'fewer pool genes' is counted in the cell of level 3, so a "
     "unit whose class (decoys: class and category) holds fewer than m (r) pool genes takes all of them, and one with "
     "none leaves its pairs out of M10 (leadlag/matching.py, ladder). Not taken: the half-rise bin of level 0 as the "
     "category, the rank of q as a fourth term for decoys, or pool genes of the other class for a short unit.",
     "can change the controls and decoys of the units that reach level 3, where a decoy is matched on the timing of "
     "its TF only through the class and the two-valued category, and the shortfall counts; through them T and the M10 "
     "decisions; written before the C2 simulation run started"),
    ("int_c2_matching_4", "module_design",
     "leadlag.matching, 'the pool of a target g = the non-TF reference-set genes other than g that lie outside the "
     "reference targets (shared.control_exclusion_references) of every TF of g in the analysed pair set. The pool of a "
     "TF a = the non-TF reference-set genes outside a's reference targets and outside the matched sets of a's "
     "targets', with sim.leadlag_m10, 'Controls (m = 3), decoys (r = 3), the matching ladder (leadlag.matching) and T "
     "(leadlag.m10) are computed from the dataset's estimated one-gene quantities on its u, after the screen of "
     "sim.leadlag_methods': in a simulated dataset the reference set of a mode is every evaluated gene (TFs, targets "
     "and pool genes) that passes the screen in that mode, and only the TF genes carry the TF flag; the analysed pairs "
     "are the pairs of the graph with both genes screened; the reference targets of a TF are all its targets in the "
     "simulated graph, so another target of the graph can be a control of a target with which it shares no TF, and a "
     "decoy of a TF of which it is no target and in no matched set of whose targets it lies; detection is the share of "
     "all n cells with a nonzero count, the mean is that of x over all n cells, and R2_t, class and half-rise position "
     "are those of the mode's own curves; each mode draws its sets from the same two labels (leadlag/matching.py, "
     "target_pools, tf_pools; sim/leadlag/replicate_m10.py, gene_table). Not taken: controls and decoys from the 2,000 "
     "pool genes only.",
     "can change who can be a control or a decoy, hence T, its null and the M10 decisions that sim.switch_register "
     "entry 4 reads; written before the C2 simulation run started"),
    ("int_c2_m10_1", "module_design",
     "leadlag.m10, 'over the J pairs with m_g >= 1 and r_a >= 1' and 'Secondary, descriptive: Theta_TF (D without its "
     "decoy term) and Theta_decoy, with the same permutation and interval', with sim.leadlag_m10, 'M10_TF (Theta_TF "
     "without decoy, gene-level permutation)': Theta_TF is T with theta_P(a, k) in the place of D(a, k), and "
     "Theta_decoy is T with the mean of theta_P over the decoys of a in that place, the same contrast of the target "
     "against its controls with the decoys in the TF role; both run over the J pairs of T, so T = Theta_TF - "
     "Theta_decoy, and M10_TF and M10_pair test over the pairs of M10; a pair of which any theta_P over its TF and "
     "decoys and the members of its target's matched set is undefined at a window leaves the statistic at that window "
     "only and is counted; with no pair left the statistics, p-values and limits have no value and the row is a "
     "failure (leadlag/m10.py, contributions, Contributions). Not taken: Theta_TF over every pair with a control, also "
     "where its TF has no decoy, or Theta_decoy as the plain mean of theta_P over the decoy pairs.",
     "can change the reported Theta_decoy, and Theta_TF and the M10_TF rows only in a dataset in which a TF has no "
     "decoy; J of a window only where a curve is exactly constant over a grid; written before the C2 simulation run "
     "started"),
    ("int_c2_m10_2", "module_design",
     "sim.leadlag_m10, 'M10_pair (Theta_TF with a pair-level replacement: an independent control per pair)': the "
     "matched sets are the gene-level sets of the dataset; a draw picks, independently for every pair, one member of "
     "the matched set of the pair's target uniformly, which takes the place of the target in that pair while the other "
     "members are its controls, so two pairs of one target can take different members (leadlag/m10.py, "
     "permutation_test). Not taken: new controls drawn per pair, with the matching made again at the pair level.",
     "can change the M10_pair rows of sim_leadlag_m10.csv, comparison rows that no rule reads; written before the C2 "
     "simulation run started"),
    ("int_c2_m10_3", "module_design",
     "sim.leadlag_m10, 'each with Besag-Clifford sequential stopping (h = 20, B_max = 1,999; shared.resampling_rules "
     "(iii); suffix .perm.<method>)', with sim.leadlag_methods, 'the matched sets and the decoys are computed once per "
     "dataset from its full-data lattice curves (leadlag.curves) and are used at every Lambda': one sequence of B_max "
     "permutations per method and dataset serves the three windows; each window stops at its own 20th exceedance, and "
     "the whole block of draws is taken whether or not a test stops; a draw exceeds unless |T*| is below |T| by more "
     "than a rounding tolerance, so that the observed assignment, when drawn, counts; an exact enumeration would "
     "replace sampling only if the number of assignments were at most B_max, which no design reaches (leadlag/m10.py, "
     "permutation_test, sequential_p). Not taken: a sequence of draws per window, or draws only up to the stopping "
     "draw.",
     "can change the dependence between the decisions at the three windows, which the paired differences of "
     "leadlag.lambda_rule read; not the law of the test at one window; written before the C2 simulation run started"),
    ("int_c2_m10_4", "module_design",
     "sim.leadlag_m10, 'M10u (200 sets of uniformly drawn pool genes replacing the targets, unmatched; suffix .m10u)', "
     "which gives the sets and neither the statistic nor the test: the statistic is S, the mean over the J pairs of "
     "M10 at the window of the oriented theta_P of the pair; a set replaces every target, in all of its pairs, by one "
     "gene drawn uniformly, independently for every target, from the pool genes of the dataset that pass the screen in "
     "the mode, without matching and without exclusions; each new pair carries the orientation of its own full-data "
     "curves; the two-sided p-value is (1 + #{|S*_b - mean S*| >= |S - mean S*|}) / (200 + 1), centred at the mean "
     "over the sets; without a screened pool gene the rows are a failure (leadlag/m10.py, m10u; "
     "sim/leadlag/replicate_m10.py). Not taken: T itself, whose second term needs matched controls, a test without "
     "centring, distinct genes within a set, or all 2,000 pool genes whatever their screen.",
     "can change the M10u rows of sim_leadlag_m10.csv, comparison rows that no rule reads; written before the C2 "
     "simulation run started"),
    ("int_c2_m10_5", "module_design",
     "leadlag.m10, 'TFs and target genes are resampled with replacement, independently; a pair is weighted by the "
     "product of its TF's and its target's multiplicities, and the pair terms are held fixed', with sim.leadlag_m10, "
     "'the pigeonhole interval of M10 (B = 500; suffix .pigeonhole) and, as a comparator, a target-only bootstrap "
     "interval (B = 500; suffix .targetboot)': the resampled units are the TFs and the targets of the J pairs of the "
     "window; the value of a resample is the weighted mean of the pair terms, sum w term / sum w; a resample whose "
     "weights sum to 0 is drawn again and counted; the limits are the 2.5% and 97.5% percentiles by linear "
     "interpolation; the target-only interval resamples the targets alone, a pair being weighted by the multiplicity "
     "of its target; the decision of an interval row is that 0 lies outside the interval, next to the coverage of the "
     "DiD truth of its dataset (leadlag/m10.py, pigeonhole_interval, target_bootstrap_interval). Not taken: Poisson(1) "
     "weights, or a resample of zero weight dropped.",
     "can change the coverage rows of sim_leadlag_m10.csv, which no rule reads; written before the C2 simulation run "
     "started"),
    # leadlag/size_formula.py, leadlag/pipeline.py: the size formula, the in-sample ordering and the halves
    ("int_c2_size_formula_1", "module_design",
     "leadlag.size_formula, 'R_X, R_Y are the sample autocorrelation functions of the two genes' demeaned lattice "
     "curves on [0, 1], with lags on the lattice' and 'R*_X and R*_Y, each gene's mean ACF over its first 20 M3 "
     "shuffle curves': a curve is demeaned over all 2,001 lattice points and R(l) = sum_j c_j c_(j+l) / sum_j c_j^2 "
     "over the lattice points j with j + l on the lattice, without a wrap and with the full sum of squares as the "
     "divisor at every lag; for R* the ACF of each of the first 20 shuffle curves, in the order of the draws, is "
     "divided by that curve's own sum of squares and the 20 functions are averaged, so R*(0) = 1; the ACFs are those "
     "of the curves at the bandwidth of the comparison (leadlag/size_formula.py, acf, mean_acf; leadlag/naive.py, m3). "
     "Not taken: the divisor n - l at lag l, a circular estimator, or one ACF from the autocovariances summed over the "
     "20 curves.",
     "can change pred of every unrelated-curves row of sim_leadlag_size_formula.csv, hence the macro nLlFormulaInside; "
     "written before the C2 simulation run started"),
    ("int_c2_size_formula_2", "module_design",
     "leadlag.size_formula, 'z = z_{1-alpha/2}', 'V_null = the variance of the pair's B shuffle draws of theta_P (M3)' "
     "and 'Along u, V_samp = the M6 cell-bootstrap variance (pseudotime fixed) and mu = 0', with sim.leadlag_metrics, "
     "'pred (the mean predicted size over the pairs and replicates of the cell)': z is the exact normal quantile at "
     "shared.alpha, so the predicted size is alpha at DE = 1; variances of draws have the divisor B - 1 over the "
     "finite draws; a prediction is written per pair at each of the three windows: for unrelated curves (M_flat, "
     "M_unrel) from the ACFs of the pair's full-data curves and of its M3 shuffle curves at each of the three "
     "bandwidths, for related curves (M_ident, h = 0.05) from the variance of the pair's 200 M6 draws of theta_P over "
     "that of its 200 M3 draws; a pair without two positive finite variances has no prediction; pred is the plain mean "
     "over the pairs of the primary pair set that have a prediction, their number and the number without one being "
     "columns, next to the pooled M3 rate of the same pair set; inside is true when lo <= pred <= hi, limits included, "
     "and empty without an interval or a prediction (leadlag/size_formula.py, predicted_size, unrelated_prediction, "
     "mean_prediction; sim/leadlag/replicate_core.py; sim/leadlag/tables.py). Not taken: 1.96 as in "
     "motifs.size_formula, the limits of the formula for a pair without a variance, or the mean over all pairs.",
     "can change pred in the sixth decimal through z, and by the pairs left out where a pair has no prediction; the "
     "macro nLlFormulaInside at an exact boundary only; written before the C2 simulation run started"),
    ("int_c2_pseudotime_modes_1", "module_design",
     "sim.leadlag_pseudotime_modes, 'in-sample (core only; circularity): the same run with the focal genes added to "
     "the HVG candidates', with sim.leadlag_dgp, 'the ordering uses log1p(1e4 Y_O / lib_O), with lib_O the sum of the "
     "simulated ordering-gene counts': in the in-sample mode the columns of the focal genes are appended to the "
     "ordering matrix, and the ordering library of a cell is the sum of its counts over all columns of that matrix, "
     "the focal genes included (leadlag/pipeline.py, ordering_expression). Not taken: the library of the ordering "
     "genes alone.",
     "can change the in-sample rows of the core table (theta_P estimates and their shift from the gene-split mode), "
     "which no rule reads; written before the C2 simulation run started"),
    ("int_c2_pseudotime_modes_2", "module_design",
     "sim.leadlag_pseudotime_modes, 'M7 halves in the mimic designs follow leadlag.half_samples with S_sim = 100 "
     "halves (50 complementary pairs; all distinct halves when fewer exist)', 'an oracle half re-ranks u* within the "
     "half' and 'Each half re-estimates HVGs, PCA, kNN, the diffusion map and DPT with the root jitter of "
     "sim.leadlag_root': one set of donor halves (and one of cell halves) per dataset serves the oracle mode, the "
     "gene-split mode and the two-group placebo; the halves are drawn by the design function of the pseudotime stage "
     "on donor names whose text order is the order of the donor codes; a half takes the rows of the full-data ordering "
     "expression and the pseudo-state labels of the full dataset, and its highly variable genes, PCA, neighbours, "
     "diffusion map, root and DPT are its own; the full-data run takes its root without jitter (leadlag/pipeline.py, "
     "donor_halves, cell_halves, dpt_ordering). Not taken: halves drawn per mode, or pseudo-states defined again "
     "within a half.",
     "can change the dependence between the M7 rows of the modes of a dataset (the difference between the oracle and "
     "the gene-split mode is paired on the same halves) and the root cells of a half; no law of a row; written before "
     "the C2 simulation run started"),
    # sim/leadlag/inputs.py, sim/leadlag/shapes.py, sim/leadlag/expect.py, sim/leadlag/dgp.py: inputs and generator
    ("int_c2_inputs_1", "module_design",
     "sim.leadlag_inputs, 'The values that committed tables hold are written in the sim keys as S1 values', with "
     "sim.design_inputs, 'a design value quoted in a sim key is the S1 value, in a committed design table', "
     "sim.leadlag_root, 'B_plasma 0.597 / 0.403', and sim.leadlag_ofat, 'rho_lib = 0.365' and 'from 0.369 to 0.581': "
     "the generator takes N_L, D_L, n_O, the pseudo-state shares, rho_lib and the two non-library fractions from the "
     "committed design tables with all their digits (for B_plasma q_root = 18,963 / 31,779 = 0.596715, rho_lib = "
     "0.364802, fractions 0.368853 and 0.581371), not the rounded figures that the keys print; L_med is the "
     "exponential of the median of log lib over the lineage cells, and s_lib the standard deviation of log lib with "
     "divisor n - 1 (sim/leadlag/inputs.py; sim/leadlag/dgp.py). Not taken: the printed three-decimal values as the "
     "parameters, or the divisor n.",
     "can change the pseudo-state cut of a dataset by one or two cells, and the depth trend of ofat8 and the "
     "non-library share of ofat9 in the fourth digit; no label and no claim; written before the C2 simulation run "
     "started"),
    ("int_c2_inputs_2", "module_design",
     "sim.leadlag_mechanisms, 'drawn with replacement from L's screened TFs and screened E2 targets', with "
     "sim.leadlag_inputs, 'the medians of detect_frac and of r2_t over the TFs and over the E2 targets that pass "
     "leadlag.evaluability_screen', and sim.leadlag_dgp, 'a gene drawn with replacement from L's E_extra genes': the "
     "TF pool is every TF of the lineage that passes the screen, with or without an E2 pair (405 in B_plasma, of which "
     "234 have an E2 pair); the target pool is the distinct targets of the screened E2 pairs (1,709); a gene that is "
     "both is in both pools; the medians r_TF and r_tgt and the shares q_TF and q_tgt are taken over these pools; a "
     "set copies the detection and the R2_t of one drawn gene together; the E_extra pool is the E_extra genes with an "
     "R2_t, in the order of their gene ids (sim/leadlag/inputs.py, gene_pools). Not taken: the TFs of the E2 pairs "
     "only, or detection and R2_t drawn from two genes.",
     "can change r_TF, the marginals of the TF sets of the mimic and global-test designs and the expected screen-pass "
     "share that sim.leadlag_mimic reports (the TFs of the E2 pairs alone would give q_TF 0.968 in place of 0.948 for "
     "B_plasma); written before the C2 simulation run started"),
    ("int_c2_dgp_1", "module_design",
     "sim.leadlag_dgp, 'kappa is set once per design by bisection so that the mean Cramer's V of donor x decile of u* "
     "over 20 seeded datasets equals the design target' (stream sim.leadlag.<design>.calib): every design that draws "
     "tau with more than one donor has its own kappa from its own stream, the one-factor designs and the global-test "
     "design included, although their n, D and target are those of the core; the 20 datasets have the n and D of the "
     "design and come from one array of uniforms kept through the bisection; the bracket is [0, 8] with 30 halvings "
     "and kappa is the midpoint of the last interval; V has no bias correction and the decile of a cell is min(int(10 "
     "u*), 9), as in the pseudotime stage (sim/leadlag/dgp.py, calibrate_kappa, design_kappa). Not taken: the kappa of "
     "the core for the one-factor designs that keep its n, D and target.",
     "can change the marginal law of tau of a design slightly (kappa lies between 0.791 and 0.803 over the designs of "
     "the core's n, D and target, by their streams alone), so the reused genes of the core achieve a detection and an "
     "R2 slightly off their targets there; the achieved values are in the calibration record of each design; no label "
     "and no claim; written before the C2 simulation run started"),
    ("int_c2_dgp_2", "module_design",
     "sim.leadlag_dgp, 'a logistic sigmoid with probability 0.6 (increasing or decreasing with probability 1/2 each; "
     "centre ~ U(0.05, 0.95), width ~ U(0.03, 0.15)) or a Gaussian pulse with probability 0.4 (centre ~ U(0.10, 0.90), "
     "sd ~ U(0.03, 0.15))' and 'rescaled to [0, 1] over tau in [0, 1]': the sigmoid is 1 / (1 + exp(-(t - centre) / "
     "width)), the width being its scale; a decreasing sigmoid is one minus the rescaled increasing one; the pulse is "
     "exp(-(t - centre)^2 / (2 sd^2)); each is rescaled by its exact smallest and largest value over [0, 1]; every "
     "shape takes its value at 0 for a negative time, which only the delays and the kinetic integral ask for "
     "(sim/leadlag/shapes.py, phi). Not taken: the width as a 10% to 90% rise time, or a pulse rescaled by its values "
     "at 0 and 1.",
     "can change every shape of the simulation and so every simulated count; no label and no claim; written before the "
     "C2 simulation run started"),
    ("int_c2_dgp_3", "module_design",
     "sim.leadlag_dgp, 'At each of 20 bisection steps of b_g on [0, 10], a_g is solved by bisection for the expected "
     "detection p_g' and 'When the R2 at b_g = 10 is below r_g, b_g = 10 and the gene is counted. Each design records "
     "the achieved |R2 - r_g| and |detection - p_g|, with tolerance 0.002 for each', with sim.leadlag_mechanisms, 'the "
     "floor c_Y in [0.05, 1) (Hill links and kinetics) so that its R2 equals r_tgt, with c_Y = 0.05 and a count when "
     "r_tgt is not reached': the bound is tested first; otherwise 20 halvings, at each of which a is solved by 60 "
     "halvings of the bracket [-40, 10], and b is the midpoint of the last interval, with a solved once more at that "
     "b; the floor c is found by the same bisection over [0.05, 1], the R2 falling as c rises; the population R2 and "
     "detection are taken at donor effect 0 over the 400 bin centres with equal weights; a gene outside the tolerance "
     "is recorded and nothing stops; a flat gene and a gene at a bound are not held to their R2; the counts at a "
     "bound, the sets outside the tolerance and the largest errors are in the calibration record of each design and "
     "are printed by the calibration command (sim/leadlag/expect.py, calibrate; sim/leadlag/dgp.py, build_params). Not "
     "taken: b as the 20th midpoint tested, with its a, or an error that stops the calibration for a gene outside the "
     "tolerance.",
     "can change b by at most 5e-6 and so single counts; no table value and no claim; written before the C2 simulation "
     "run started"),
    ("int_c2_dgp_4", "module_design",
     "sim.leadlag_dgp, 'the ordering genes and the focal pools are drawn and calibrated once under the core law and "
     "are reused unchanged by the one-factor designs' and 'ofat6 re-solves (a, b) of its focal genes at detection "
     "0.10', with sim.leadlag_ofat, 'focal detection 0.10 (focal (a, b) re-solved)': a design that reuses sets takes "
     "their a, amplitude and shape unchanged, and what they achieve (detection, R2, truth curves) is computed under "
     "its own law, which differs from that of the core through its factor and its own kappa (row int_c2_dgp_1); ofat6 "
     "solves every focal pool again (TF sets, target sets and the M_flat sets) at detection 0.10 with the shapes and "
     "R2 targets of the core under its own law, and keeps the ordering genes of the core; the global-test design holds "
     "the ordering genes of the core under its own kappa (sim/leadlag/dgp.py, build_params). Not taken: the focal sets "
     "of ofat6 solved under the law of the core.",
     "can change a and b of the focal sets of ofat6 slightly; in a design that reuses sets the achieved detection and "
     "R2 are not the targets, its law differing from that of the core, which the calibration record states without a "
     "tolerance; written before the C2 simulation run started"),
    ("int_c2_root_1", "module_design",
     "sim.leadlag_root, 'root = the cells whose tau is below the q_root quantile of the simulated cells' tau and "
     "terminal = the cells whose tau is above its (1 - q_term) quantile': with q_i = (midrank(tau_i) - 1/2) / n over "
     "all n cells of the dataset, root = q_i < q_root and terminal = q_i > 1 - q_term, strictly, tied cells sharing a "
     "state; the shares are the table values of row int_c2_inputs_1; the masks are those of the full dataset, and a "
     "half takes its rows of them (sim/leadlag/dgp.py, pseudo_states). Not taken: an interpolated quantile of tau.",
     "can change the state of at most one or two cells per dataset, and through the root rule the root cell of an "
     "ordering; no claim; written before the C2 simulation run started"),
    ("int_c2_mechanisms_1", "module_design",
     "sim.leadlag_mechanisms, 'Replicate r uses the sets (r P_f + i) mod 50, i = 0..P_f - 1, in every cell', with "
     "sim.leadlag_mimic, 'of replicate r uses the TF sets (4 r P_f + k P_f + i) mod 50': pair i of a cell takes the TF "
     "set and the target set of the same index, because a target set is calibrated against the TF set of its index; "
     "P_f is that of the cell, so cells with different P_f step through the pools at different speeds; in the four "
     "delay-0 mechanisms of a mimic design the target set takes the index of the TF set, (4 r P_f + k P_f + i) mod 50; "
     "M_flat, which has no profile, has pools of its own (50 TF sets and 50 target sets, each a detection only), "
     "indexed (r P_f + i) mod 50 with its P_f (sim/leadlag/design.py, set_index, pairs). Not taken: target sets by (r "
     "P_f + i) mod 50 in the delay-0 mechanisms of a mimic design, which would pair a target set with a TF set it was "
     "not calibrated against.",
     "can change which sets a replicate uses and, for the alternative, the truths of the delay-0 pairs that "
     "sim.switch_register entries 5 and 6 read; under the reading taken a delayed or kinetic pair can share a TF shape "
     "with a delay-0 pair of its replicate, the key asking disjoint TF sets for the delay-0 pairs only; written before "
     "the C2 simulation run started"),
    ("int_c2_mechanisms_2", "module_design",
     "sim.leadlag_mechanisms, 'TF: eta_X = a_X + b_X phi_X(tau) + eps_i, with eps_i ~ N(0, 0.3^2) per cell', 'the "
     "log-rate of Y gets + 0.5 exp(-d/0.02) eps_i' and 'with amplitude b_Y and no coupling': one eps is drawn per "
     "focal pair and cell and is shared by the two genes of that pair only, and one eps' per M_ident pair and cell; "
     "for a Hill or kinetic target, whose formula is a rate, the coupling term is added to the logarithm of that rate; "
     "a coupled target has no cell fluctuation of its own beyond the coupling term, and the target of M_unrel has none "
     "at all; the TF of an M_flat pair carries eps as every TF does (sim/leadlag/shapes.py, Mechanism; "
     "sim/leadlag/dgp.py, generate). Not taken: one eps per cell shared by every pair of the dataset, or an "
     "independent N(0, 0.3^2) term in every target.",
     "can change the within-cell variance of every target, hence its calibrated amplitude and its r_res truth, and, "
     "for the alternative of one eps per cell, the independence of the pairs of a dataset; written before the C2 "
     "simulation run started"),
    ("int_c2_ofat_1", "module_design",
     "sim.leadlag_ofat, 'sparse window: 0.25% of the cells uniform in tau within (0.35, 0.55), the rest Beta(0.6, 1.6) "
     "outside it': the design density is the mixture with weight 0.0025 on U(0.35, 0.55) and 0.9975 on Beta(0.6, 1.6) "
     "restricted to the outside of the window, so the number of cells in the window is random; the donor shift of "
     "sim.leadlag_dgp acts on this density as in every design, so the share of the marginal law of tau inside the "
     "window is 0.25% only at kappa = 0 (sim/leadlag/dgp.py, Density). Not taken: exactly 0.25% of the cells placed in "
     "the window.",
     "can change the number of cells in the window of an ofat2 dataset (binomial around 7.5 of 3,000 in place of a "
     "fixed number); no claim; written before the C2 simulation run started"),
    ("int_c2_ofat_2", "module_design",
     "sim.leadlag_dgp, 'gamma_dg ~ N(0, 0.3^2) per gene and donor', with sim.leadlag_ofat, 'D = 1', and "
     "sim.leadlag_truth, 'm*_g(u*) = E[log1p(1e4 Y / lib) | u*] at donor effect 0': in ofat4 the effect of the single "
     "donor is drawn as in every design, the formula having no exception for one donor, so the log-rate of every gene "
     "in a dataset is shifted by one N(0, 0.3^2) draw that no donor adjustment can remove, while the truth is at donor "
     "effect 0; kappa is 0 and the design has no target for Cramer's V (sim/leadlag/dgp.py, generate). Not taken: "
     "gamma = 0 when D = 1.",
     "can change the level and so the detection of each gene in a dataset of ofat4, the screened share of its pairs "
     "and its bias against a truth at donor effect 0; how far the lead-lag statistics move was not measured; no rule "
     "reads the design; written before the C2 simulation run started"),
    ("int_c2_ofat_3", "module_design",
     "sim.leadlag_ofat, 'zero inflation: extra zeros with probability 0.1 for every gene', with sim.leadlag_truth, "
     "'with the extra zeros of ofat7': a count is replaced by 0 with probability 0.1 independently for every gene and "
     "cell, also between the two genes of a pair, the indicators being drawn after all counts; in the truths E[x] and "
     "E[x^2] are multiplied by 0.9 and the cross-moment of a pair by 0.81 (sim/leadlag/dgp.py, nb_counts; "
     "sim/leadlag/expect.py). Not taken: one indicator per cell shared by its genes.",
     "can change the counts of ofat7 and its r_res truth; no rule reads the design; written before the C2 simulation "
     "run started"),
    ("int_c2_ofat_4", "module_design",
     "sim.leadlag_dgp, 'log lib_i ~ N(log L_med, s_lib^2)', with sim.leadlag_ofat, 'log lib_i = log L_med + beta (u*_i "
     "- 1/2) + N(0, sigma^2)', 'lib_nondom_i = (1 - f_i) lib_all_i' and 'f_bar is its mean over the cells': the "
     "library of a cell is a positive real number, neither rounded to a count nor clipped; it is the mean factor of "
     "every count of the cell and the divisor in x; ofat8 and ofat9 transform the same n normals as the core; in ofat9 "
     "f_i = f_root + (f_term - f_root) u*_i and f_bar is the mean of f_i over the cells of the dataset, which is "
     "(f_root + f_term) / 2 exactly, u* being a midrank time; the counts are proportional to lib_nondom, and lib_all "
     "is kept beside it (sim/leadlag/dgp.py, draw_library). Not taken: whole-number libraries, or f_bar as the mean "
     "under the design law.",
     "can change every count through the form of the library; no claim; written before the C2 simulation run started"),
    ("int_c2_ofat_5", "module_design",
     "sim.leadlag_ofat, 'The design is analysed with lib_<layer>_nondom (primary) and with the all-gene library "
     "(shared.size_factor_sensitivity). Both analyses are judged against the truth under lib_nondom (closure "
     "removed)': the ordering of the dataset is made once, from the ordering expression with the library of the "
     "ordering genes' own counts, and serves both analyses; under the all-gene library the evaluated expression is "
     "log1p(1e4 Y / lib_all), R2_t and so the screen are those of that expression, r_res regresses on log lib_all and "
     "Spearman(lib, u) uses lib_all; the truth columns are the same in both analyses; each method starts both analyses "
     "from the same stream (sim/leadlag/replicate_core.py). Not taken: an ordering expression normalised by lib_all in "
     "the second analysis, or a truth under lib_all.",
     "can change the rows of the all-gene library of ofat9 in sim_leadlag_ofat.csv, which no rule reads; written "
     "before the C2 simulation run started"),
    ("int_c2_mimic_1", "module_design",
     "sim.leadlag_mimic, 'u* = that u + N(0, 0.002^2), reflected into (0, 1); tau = the real lineage's empirical "
     "quantile function of the full-data DPT (scaled to [0, 1]) at u*': the DPT is divided by its largest finite "
     "value; the quantile function is the linear interpolation of the sorted values at the positions (k - 1/2) / n, "
     "constant below the first and above the last, so that it returns to each real cell its own DPT at its own u; the "
     "reflection is at 0 and at 1; the u* of a mimic cell is the drawn value itself, not a rank among the simulated "
     "cells, and the oracle mode ranks it; the copied DPT is not used otherwise (sim/leadlag/inputs.py; "
     "sim/leadlag/dgp.py, draw_mimic_cells). Not taken: the step-function inverse of the empirical CDF, or tau = the "
     "copied DPT, which would not follow the noise of u*.",
     "can change the tau of a mimic cell between two order statistics of the real DPT and so the counts of its "
     "ordering genes; no table value by itself and no claim; written before the C2 simulation run started"),
    ("int_c2_mimic_2", "module_design",
     "sim.leadlag_mimic, 'Per replicate the share of delay-0 pairs that pass leadlag.evaluability_screen and the share "
     "whose TF has a landmark-class lattice curve are recorded' and its sentence on the share of focal TF centres "
     "inside the gap window, with sim.leadlag_inputs, 'the u range of the gap window of leadlag.gap_flag': the window "
     "is the widest interval between two DPT order statistics whose interior holds fewer than 0.5% of the lineage "
     "cells, the first one at a tie, and its u range is the closed range between the quantile times of its two "
     "bounding cells (0.594119 to 0.599122 for B_plasma); the share of centres is taken per dataset over the 96 pairs "
     "with a TF profile, the centre being the midpoint of a sigmoid or the centre of a pulse on the u* scale, the 4 "
     "M_flat TFs having none; the two per-replicate shares are both over the 64 delay-0 pairs, per mode, the landmark "
     "share by the class of the estimated full-data curve whatever the screen (sim/leadlag/inputs.py; "
     "sim/leadlag/replicate_mimic.py). Not taken: the open range, the share over 100 TFs, or the landmark share among "
     "the screened pairs.",
     "can change the reported share of centres by the factor 96/100 and the reported landmark share; no simulated "
     "number, no rule and no claim; written before the C2 simulation run started"),
    ("int_c2_streams_1", "module_design",
     "sim.leadlag_streams, 'with the suffixes .cells (mimic cell draws), .halves, .half_root.<kind>.h<iii>, "
     ".cellhalves, .two_group, .two_group.<kind>.h<iii>, .two_group_expected, .<method> (null and bootstrap draws of "
     "each method)': the method token is the name of the method as the keys write it (.M1, .M3, .M5z; on the placebo "
     "<dataset>.two_group.<method>); no label carries a mode, a window, a bandwidth, a library or a curve variant, and "
     "every analysis of a dataset builds a new generator from the label of its method, so M3 permutes the cells by the "
     "same sequence in the oracle and the gene-split mode, at the three bandwidths, under both libraries of ofat9 and "
     "for both curve variants of the placebo, and M6 draws the same weights in both modes; the 100 reorderings of the "
     "expected two-group curves come in sequence from the one label .two_group_expected; M7, M7c, M8 and M9 have no "
     "stream of their own, their draws being the halves (sim/leadlag/design.py, Streams; "
     "sim/leadlag/replicate_core.py; sim/leadlag/replicate_mimic.py). Not taken: a suffix per mode, bandwidth or "
     "library, lower-case method tokens as in leadlag.streams, or an index per reordering.",
     "can change every null and bootstrap draw of the simulation (other seeds, the same laws) and the dependence "
     "between the rows of one dataset: differences between modes, bandwidths and libraries are paired more closely "
     "than with independent draws; written before the C2 simulation run started"),
    ("int_c2_streams_2", "module_design",
     "sim.leadlag_streams and sim.leadlag_dgp, which name the streams and are silent on the order of the draws within "
     "a stream (numerical and ordering settings that fix the realised draws): the pairs of a dataset are listed by "
     "profile (sigmoid, then pulse), within a profile by mechanism in the order of the key, M_flat last, and the gene "
     "columns are the ordering genes, then the TF and the target of each pair; on the dataset stream the core geometry "
     "draws the uniforms of the cells in donor order, the library normals, the donor effects gene by gene (those of an "
     "M_flat pair drawn and set to 0), eps pair by pair, eps' of the M_ident pairs, then the counts gene after gene "
     "and, in ofat7, the extra-zero uniforms after all counts; a mimic dataset draws its cells on the suffix .cells "
     "(per donor the positions of the copied cells, then the noise of u*); on the design streams a shape is drawn for "
     "every ordering gene, also for a flat one, the sets of one profile before the next, and the M_flat sets last; a "
     "null draw of M1, M2, M3 and M13 is one permutation of the cells that serves all pairs, M4 draws per window and "
     "M5 and M5z per pair; controls are drawn for the targets in the order of their gene ids, then decoys for the TFs "
     "(sim/leadlag/design.py, pairs; sim/leadlag/dgp.py; leadlag/naive.py; leadlag/matching.py, match). Not taken: any "
     "other order, or one permutation per pair and draw.",
     "can change every realised dataset and draw, not their law and no claim; a test rebuilds a dataset from plain "
     "generator calls in this order; written before the C2 simulation run started"),
    # sim/leadlag/truth.py: truths
    ("int_c2_truth_1", "module_design",
     "sim.leadlag_truth, 'the library law at u*, as 20 equal-probability classes (core, one-factor and M10 designs: "
     "the design law, conditional on u* in ofat8, and lib_nondom in ofat9; mimic designs: the libraries of L's cells "
     "with u within 0.01 of u*)': a class stands for one library value, the exponential of the mean of log lib over "
     "the class, which is the mean factor of the count and the divisor in x; the core law gives one set of classes for "
     "every u*, ofat8 and ofat9 one set per point; in a mimic design the classes of a point are those of the lineage "
     "cells with |u - u*| <= 0.01, the window cut at 0 and 1, sorted by library and cut into 20 classes of equal "
     "probability under their empirical law, a cell at a cut belonging to both classes in proportion when the number "
     "of cells is no multiple of 20 (sim/leadlag/expect.py, normal_library_classes; sim/leadlag/dgp.py, "
     "library_classes, lineage_library_classes). Not taken: the median or the mean library of a class, or classes of "
     "whole cells whose counts differ by one.",
     "can change every truth and every calibrated parameter by a small amount (the class values of a window in the "
     "fourth digit in a mimic design); no label and no claim; written before the C2 simulation run started"),
    ("int_c2_truth_2", "module_design",
     "sim.leadlag_truth, 'Ranks on truth curves: values that differ by less than 1e-9 times the curve's range are ties "
     "(average ranks)': the range is that of the gene's whole lattice curve, the largest minus the smallest of its "
     "2,001 values; within a window the sorted values form one tie group while each differs from its predecessor by "
     "less than the tolerance, strictly, so ties are chained and a run of small steps is one group even when its ends "
     "lie further apart; the tolerance is used for ranks only, on primary and secondary truth curves, never for rho_P, "
     "the zero-variance rule or the peak lag, and never on estimated curves, where only equal values are ties "
     "(leadlag/theta.py, lag_correlations; sim/leadlag/truth.py, curve_statistics). Not taken: the range of the 101 "
     "values of the window, groups anchored at their smallest value, or no tolerance.",
     "can change the theta_S truths, most for the alternative without a tolerance, which ranks rounding noise in the "
     "flat tails of a truth curve; among them the truths of the landmark pool that sim.switch_register entry 6 reads; "
     "written before the C2 simulation run started"),
    ("int_c2_truth_3", "module_design",
     "sim.leadlag_truth, the same passage, with leadlag.curves, 'A gene whose curve has zero variance over the u_g of "
     "a Lambda is not evaluable at that Lambda on that run', silent on a truth curve whose values on a grid are equal "
     "within the tolerance: when the 101 values of a truth curve on one shifted grid u_g + tau/2 of a window form one "
     "tie group, the curve has no correlation at that lag and the pair has no truth at that window, for theta_P as for "
     "theta_S, the peak lag included; rho_P(0) and s_true are missing too when the grid u_g itself is tied; a pair "
     "without a truth at a window is counted and left out of bias, coverage and type-S rate at that window, while its "
     "rejection of theta = 0 needs no truth; this goes beyond the words of the key, under which theta_P would be the "
     "Pearson correlation of values that differ by rounding (sim/leadlag/truth.py, tied_grids). Not taken: the Pearson "
     "correlation on whatever the double-precision values give.",
     "can change, for few pairs, whether a truth exists: an M_unrel target, or another ordering-type gene, whose shape "
     "lies at the very end of the time axis, where few cells are; such pairs are counted per cell and window; written "
     "before the C2 simulation run started"),
    ("int_c2_truth_4", "module_design",
     "sim.leadlag_truth, 'M_flat: theta_true = 0 by convention' and 's_true = sign(rho*_P(0)) (+1 when it is 0)': the "
     "asymmetries, theta_P and theta_S of an M_flat pair are exactly 0, primary and secondary, in every design; where "
     "its truth curves are constant rho*_P(0) does not exist and s_true is missing, the '+1 when it is 0' of the key "
     "being read for a correlation that exists, so such a pair has no outcome in the share of pairs with s_hat != "
     "s_true; where its truth curves follow the library law (ofat8, ofat9, the mimic designs) s_true, the class, the "
     "half-rise positions and the peak lag are evaluated on them; a pair of another mechanism with a constant truth "
     "curve gets the same zeros; a truth that is constant over its 402 points is written back as an exact constant on "
     "the lattice; the r_res truth of an M_flat pair is evaluated, its target carrying 0.5 eps_i "
     "(sim/leadlag/truth.py, pair_truth). Not taken: s_true = +1 for a constant truth curve, under which the share "
     "with s_hat != s_true would be near one half in the M_flat cells.",
     "can change the rows of the share with s_hat != s_true in the M_flat cells of the core and of ofat1 to ofat7 (no "
     "outcome in place of a share near one half), which no rule reads; the peak-lag truth of an M_flat pair in ofat8, "
     "ofat9 and the mimic designs is an argmax over the correlations of two nearly proportional curves and carries no "
     "information; written before the C2 simulation run started"),
    ("int_c2_truth_5", "module_design",
     "sim.leadlag_truth, 'The secondary theta_S,true of M_ident in every design, and of a monotone link at delay 0 in "
     "the designs whose library law does not depend on u* (the core design and ofat1-ofat7), is 0 by P5 and is set to "
     "0, not evaluated numerically': the monotone links at delay 0 are M_aff, M_hill02 and M_hill08; only the "
     "secondary Spearman truth is set to 0, and the primary theta_S truth and both theta_P truths of these pairs are "
     "evaluated on their curves; M_ident has every asymmetry exactly 0, primary and secondary, with s_true = +1 and a "
     "peak lag of 0; in a mimic design the rule is not applied, as the key states (sim/leadlag/truth.py, pair_truth). "
     "Not taken: the primary theta_S truth of a monotone link set to 0 as well.",
     "can change the smoothing-bias rows of theta_S in the core and one-factor designs; the primary theta_S truth of a "
     "Hill link is not 0, the smoothed images being ranked with the tie rule of row int_c2_truth_2; in the mimic "
     "design that sim.switch_register entry 6 reads every truth of these links is evaluated; written before the C2 "
     "simulation run started"),
    ("int_c2_truth_6", "module_design",
     "sim.leadlag_truth, 'Non-coverage, and the rejection rate of the null theta = theta_true, use s_hat A*', 'as a "
     "secondary measure, against s_hat A*' and 'Secondary truth: the same definitions applied to m*_g itself': the "
     "oriented truth s_hat A* is exactly 0 where A* = 0, whatever s_hat; a secondary truth carries the sign of the "
     "secondary curves' own rho_P(0), and the smoothing bias is the primary minus the secondary truth, each with its "
     "own orientation; the peak-lag truth exists with s_true only, and the bias of the peak lag is taken over the "
     "pairs with s_hat = s_true; a sign error is an estimate whose product with the truth is negative, without an "
     "outcome where the truth is exactly 0 or missing, and the type-S rate is its share among the rejections of theta "
     "= 0 that have an outcome; M13, which has no theta, takes the truth of theta_P of its pair and window, a call of "
     "'TF leads' being an error where that truth is negative; M1 and M2, which have no window, and M11 have no type-S "
     "rate (sim/leadlag/truth.py; sim/leadlag/replicate_core.py; sim/leadlag/tables.py). Not taken: secondary truths "
     "under the primary s_true, a peak-lag truth under s_hat, or the sign of the M13 statistic as its direction.",
     "can change the sign of the smoothing bias where the two orientations differ, which methods have type-S rows, the "
     "M13 rate and the pairs of the peak-lag rows; no rule reads them; written before the C2 simulation run started"),
    ("int_c2_truth_7", "module_design",
     "sim.leadlag_truth, 'the monotonicity class, the half-rise positions and Delta_half are computed once from "
     "m*_{g,h} on the lattice', with leadlag.secondary_estimands, 'for pairs with both genes of monotone class': the "
     "truth of Delta_half is q_Y - q_X of the primary truth curves for every pair, whatever their truth classes, with "
     "a flag for the pairs whose two truth curves are monotone; an M9 row exists for a pair with two estimated "
     "monotone genes, and the tables read Delta_half in non-coverage, bias, RMSE, smoothing bias and rejection of the "
     "truth only where both truth curves are monotone (sim/leadlag/truth.py; sim/leadlag/replicate_mimic.py; "
     "sim/leadlag/tables.py). Not taken: every M9 row judged against its truth, also where a truth curve is of "
     "landmark class.",
     "can change the M9 coverage and bias rows, which no rule reads: the half-rise position of a pulse is the first "
     "lattice point at half of a net change that is at rounding level, so its truth has no meaning; written before the "
     "C2 simulation run started"),
    ("int_c2_truth_8", "module_design",
     "sim.leadlag_truth, 'r_res: the population partial correlation, given log lib, of x_X - m*_{X,h}(u*) and x_Y - "
     "m*_{Y,h}(u*) over the joint law of (u*, lib, counts)': the joint law is equal weights on the 400 bin centres "
     "times 1/20 on the library classes of a point; 'given log lib' is the linear regression of each residual on log "
     "lib with an intercept, as the estimator of leadlag.secondary_estimands regresses it, log lib being the logarithm "
     "of the class value; the curves subtracted are the primary truth curves at the bin centres, so the residual holds "
     "the smoothing bias of both genes, as the residual of the estimator does (sim/leadlag/expect.py, r_res; "
     "sim/leadlag/truth.py). Not taken: conditioning on the library class itself, or residuals from m* without "
     "smoothing.",
     "can change the r_res truth and so the bias rows of r_res and the non-coverage of the M12 interval, which no rule "
     "reads; written before the C2 simulation run started"),
    ("int_c2_truth_9", "module_design",
     "sim.leadlag_truth, 'of the leadlag.curves curves of the cell expectations E[x_i] computed from the count law', "
     "in its sentence on the two-group placebo of a simulated dataset: the expectation of a cell sums the count law "
     "alone, given every latent draw of the cell (its time, library, donor effect and eps); a reordering draws a "
     "permutation of the root-state cells and then one of the other cells, and u is the quantile time of that order "
     "over all cells; the curves are fitted at h = 0.05 with donor effects on each of the 100 reorderings and "
     "averaged; the truth is A* and the orientation of the mean curves per window, and the value tested is s_hat A* "
     "with the s_hat of the placebo's own full-data curves; a pair with a constant mean curve gets 0; the M_flat "
     "convention is not applied; for unadjusted curves the truth is 0 and nothing is drawn; the application's "
     "theta_expected is the same function on the observed x over the same 100 reorderings (sim/leadlag/truth.py, "
     "cell_expectation, two_group_orders, two_group_truth; sim/leadlag/replicate_mimic.py). Not taken: expectations "
     "over eps as well, or one generator per reordering.",
     "can change the placebo truth and the M7 rows judged against it, which no rule reads; with 100 reorderings, the "
     "number of the key, the truth carries the Monte Carlo error of the reorderings; written before the C2 simulation "
     "run started"),
    ("int_c2_truth_10", "module_design",
     "sim.leadlag_truth, 'M10: the DiD truth of a dataset is T of leadlag.m10 computed from the primary truth curves "
     "with that dataset's pairs, matched sets, decoys and orientations': each term is s_hat A*, with A* of the primary "
     "truth curves at h = 0.05 and s_hat the orientation of the dataset's own curves; the pairs are those in the "
     "statistic at the window; a combination with a constant truth curve, such as a flat pool gene, has A* = 0, so the "
     "truth stays defined; the truths of Theta_TF and Theta_decoy are formed in the same way; the truth of the cell "
     "mean is the mean of the truths over the stored datasets of the cell, mode and window; a dataset whose truth has "
     "no value has no coverage outcome and is not a failure of the method (leadlag/m10.py, with_asymmetry; "
     "sim/leadlag/truth.py, asymmetry; sim/leadlag/replicate_m10.py, did_truth). Not taken: the pairs that are defined "
     "on the truth curves in place of the dataset's pairs, or no truth where a truth curve is constant.",
     "can change the DiD truth and so the coverage rows of sim_leadlag_m10.csv, which no rule reads; flat sets are "
     "frequent among the ordering-type sets (row int_c2_sim_m10_1), so most datasets hold combinations with a constant "
     "truth curve; written before the C2 simulation run started"),
    # sim/leadlag/m10design.py, sim/leadlag/replicate_m10.py: the global-test design
    ("int_c2_sim_m10_1", "module_design",
     "sim.leadlag_m10, 'the targets and a pool of 2,000 non-target genes (never ordering genes) take parameter sets "
     "drawn with replacement from 4,000 pre-calibrated ordering-type sets' and 'H0_null: targets ordering-type, "
     "independent of every TF', with sim.leadlag_dgp, 'A gene with r_g < 0.01 is flat (b_g = 0)': the 4,000 sets "
     "follow the law of the ordering genes, flat sets included: each copies the detection and R2_t of an E_extra gene, "
     "and a set whose R2_t is below 0.01 is flat (705 of the 1,520 E_extra genes of B_plasma are below 0.01); so in "
     "H0_null nearly half of the 100 targets of a dataset are flat; a flat target passes the R2_t screen only by "
     "chance or through a trend of the depth along the estimated ordering, and one that fails takes its pairs out of "
     "the statistic; nearly half of the 2,000 pool genes are flat as well (sim/leadlag/m10design.py, build). Not "
     "taken: ordering-type sets with a trend only, drawn among the E_extra genes with R2_t >= 0.01 as the late sets "
     "are.",
     "can change J of the null cell H0_null, which is well below that of the other cells, whose targets all have a "
     "trend: the size of M10 in H0_null, which sim.switch_register entry 4 and the size claim of sim.leadlag_m10 read, "
     "is that of a test on a part of the pairs of the graph, and the evaluable share of that cell is low by design; "
     "written before the C2 simulation run started"),
    ("int_c2_sim_m10_2", "module_design",
     "sim.leadlag_m10, 'H0_late: targets are increasing sigmoids with centres ~ U(0.60, 0.90), drawn from 2,000 "
     "pre-calibrated sets', which gives neither the width nor the marginals of these sets: each late set copies the "
     "detection and R2_t of one E_extra gene with R2_t >= 0.01, drawn uniformly among those genes, and takes an "
     "increasing sigmoid with centre ~ U(0.60, 0.90) and the width U(0.03, 0.15) of the ordering-type shapes; the "
     "detection of an E_extra gene reaches down to 0.01, so a part of the late sets lies below the detection threshold "
     "0.10 of the screen whatever its shape (sim/leadlag/shapes.py, draw_late_shapes; sim/leadlag/m10design.py). Not "
     "taken: the width U(0.05, 0.10) of the focal TFs, or the marginals of the screened E2 targets, as the responders "
     "take them.",
     "can change the share of evaluable late targets and the strength of the timing confound in the cell H0_late, a "
     "named cell of sim.switch_register entry 4; written before the C2 simulation run started"),
    ("int_c2_sim_m10_3", "module_design",
     "sim.leadlag_m10, 'H0_select: the targets are the 100 genes of highest population R2 among 3,000 ordering-type "
     "candidates drawn per replicate (suffix .select)': the candidates are 3,000 draws with replacement from the 4,000 "
     "pre-calibrated sets; they are ranked by the population R2 that their set achieves under the design law, equal "
     "values to the earlier draw; the targets of the graph take the selected candidates in the order of the draws, so "
     "a target has no fixed rank; the 2,000 pool genes are drawn separately, as in the other cells; because the "
     "candidates repeat, the targets of every replicate come from the same sets of highest R2 of the pool, with their "
     "multiplicities, and several targets of a dataset can share a set (sim/leadlag/m10design.py, draw_plan). Not "
     "taken: 3,000 sets calibrated anew per replicate, candidates drawn without replacement, or targets in rank order.",
     "can change how alike the selected targets are within a dataset and across the replicates of H0_select, a named "
     "cell of sim.switch_register entry 4; the selection on temporal signal itself is as the key states; written "
     "before the C2 simulation run started"),
    ("int_c2_sim_m10_4", "module_design",
     "sim.leadlag_m10, 'Responders take the pre-calibrated set of their (TF pool set, delta), with (p, r) drawn from "
     "B_plasma's screened E2 targets': there is one responder set per TF set and delta (3 x 300), calibrated against "
     "the TF set of its index as the target of M_del002, M_del005 or M_del010; its detection and R2_t are copied "
     "together from one screened E2 target, with a separate draw for each TF set and delta; so the targets whose "
     "regulators carry the same TF set have the same parameters and truth curve, and the three alternative cells "
     "differ in the marginals of their targets as well as in delta (sim/leadlag/m10design.py, build). Not taken: one "
     "(p, r) per TF set, used at the three deltas.",
     "can change the marginals of the responders, hence the power of M10 in H1_0.02, H1_0.05 and H1_0.10 and the "
     "comparison between these cells, which condition (a) of leadlag.lambda_rule reads through their minimum; written "
     "before the C2 simulation run started"),
    ("int_c2_sim_m10_5", "module_design",
     "sim.leadlag_m10, 'each target is an M_del responder, with coupling, of one of its TFs chosen uniformly (suffix "
     ".reg); its other pairs carry no relation', with sim.leadlag_mechanisms, 'eps_i ~ N(0, 0.3^2) per cell': one eps "
     "is drawn per simulated TF and cell; it enters the TF's own log-rate and, times 0.5 exp(-delta / 0.02), the "
     "log-rate of every target that responds to that TF, so the responders of one TF are coupled to each other through "
     "it; a TF without a responder has its eps as well; the log-rate of a responder is a_Y + b_Y phi_X(tau - delta) "
     "with its donor effect and the coupling, phi_X taking its value at 0 before delta; in a null cell no target has "
     "an eps or a TF shape (sim/leadlag/m10design.py, dataset). Not taken: an eps per TF and responder.",
     "can change the dependence between the responders of one TF in the alternative cells and so the law of T there; "
     "no truth; written before the C2 simulation run started"),
    ("int_c2_sim_m10_6", "module_design",
     "sim.leadlag_m10, '100 screened E2 targets of B_plasma drawn without replacement, with every screened E2 TF of "
     "each drawn target and all their pairs to the drawn targets' and '(p, r) drawn from B_plasma's screened TFs': the "
     "targets are one draw without replacement over the distinct screened E2 targets, the TFs the distinct TFs with an "
     "E2 pair to a drawn target, and the pairs every E2 pair with a drawn target; simulated genes are roles, so a real "
     "gene that is a TF of the graph and a drawn target gives two simulated genes; a TF set copies the detection and "
     "R2_t of one of the screened TFs of the lineage, with or without an E2 pair (row int_c2_inputs_2) "
     "(sim/leadlag/m10design.py, build). Not taken: one simulated gene with both roles.",
     "can change the few genes that hold both roles and so their pairs; no law of the test; written before the C2 "
     "simulation run started"),
    # sim/leadlag/replicate_core.py, sim/leadlag/replicate_mimic.py: the analysis of a dataset and its records
    ("int_c2_methods_1", "module_design",
     "sim.leadlag_methods, 'Rates are reported over screened pairs (primary) and over all pairs, with the screened "
     "share per cell', 'M_flat pairs fail the R2_t screen by construction and are always analysed' and 'The focal "
     "pairs of ofat6 (detection at the screen threshold) are reported over all pairs as primary, with the passing "
     "share': every pair is analysed by every method of its design and mode, whatever its screen; the primary pair set "
     "of a table is the screened pairs, every M_flat pair whatever its screen, and every pair of ofat6; the pair set "
     "'all' is every pair; the screen outcome of a row is that of its mode, library and ordering (row "
     "int_c2_evaluability_screen_1) (sim/leadlag/replicate_core.py; sim/leadlag/replicate_mimic.py; "
     "sim/leadlag/tables.py). Not taken: the primary rows of M_flat over the screened M_flat pairs only.",
     "can change the primary rows of the M_flat cells (which pairs they hold: a flat gene can pass the R2_t screen by "
     "chance), among them the sizes against H0_shuf; the rule inputs use screened pairs only, as the key states; "
     "written before the C2 simulation run started"),
    ("int_c2_methods_2", "module_design",
     "sim.leadlag_methods, 'In the first 100 datasets of a mimic design also M6 (for V_M7/V_M6), M3 and one two-group "
     "placebo per dataset' and 'on which M3 and M7 run with donor-adjusted and unadjusted curves. M7c runs in the M7c "
     "arm of mimic_mono_macro': M6 and M3 (B = 200 each) run in the oracle and in the gene-split mode of replicates 0 "
     "to 99, on the full-data run of the mode; the placebo is one ordering of all cells per dataset, with the ordering "
     "of each half drawn once and used for both curve variants, on the dataset's donor halves and, where the design "
     "has cell halves, on these as M7c rows; every pair has placebo rows, with its screen outcome along the placebo "
     "ordering, and the tables pool them over all pairs, the placebo ordering carrying no mechanism; M7 on the placebo "
     "is judged against its truth under every reference and against theta_expected under the reference of the method; "
     "M3 on the placebo tests theta = 0 only; no M8, M9 or M6 runs on the placebo; the full-size designs have none of "
     "these rows (sim/leadlag/design.py, methods; sim/leadlag/replicate_mimic.py; sim/leadlag/tables.py). Not taken: "
     "M6 and M3 in the gene-split mode only, or placebo rows per mechanism.",
     "can change which descriptive rows of sim_leadlag_mimic.csv exist, and the cost; no row that a rule reads; "
     "written before the C2 simulation run started"),
    ("int_c2_run_rules_1", "module_design",
     "sim.run_rules (ii), 'the status 'decided', 'untestable' or the failure reason', with shared.mc_interval, "
     "'untestable replicates and method failures (failed fit, non-finite statistic) are counted and reported next to "
     "the rate': a failure is a procedure that returned no finite estimate, p-value, variance or limit, or that raised "
     "an error for its own data (an arithmetic or linear-algebra error, or one of the errors that the library raises "
     "for data: fewer than 3 cells in a run, a singular local design at an occupied bin, no cell with a finite time, a "
     "library that is not positive); a mode without a full-data ordering makes every planned row of the mode a "
     "failure, and a block that rests on a failed block takes its status (the size-formula rows on M3 and M6; every "
     "method of a mode on its full-data curves); the planned rows of a failed block are written with their factors; a "
     "pair that is not estimable under leadlag.m7 is a decided row, not a failure; the status 'untestable' goes to a "
     "row whose method has no test or interval on the run by its definition, which is M12 on a run with fewer than two "
     "donors (row int_c2_secondary_estimands_1), and the tables count such a row neither as a test nor as a failure; "
     "in the global-test and mimic modules any value error raised inside a block (in the mimic module also any "
     "run-time error) is taken as a failure of its rows, a wider rule than that of the core module, where any other "
     "error stops the run; in the mimic module the pseudo-state labels of a mode and, on the two-group placebo, its "
     "orderings, its truth and its expected value are blocks of this kind, so that an error there gives the failure to "
     "the planned rows of that mode, or of both curve variants of the placebo, and leaves the rows of the other modes "
     "as they are (sim/leadlag/replicate_core.py; sim/leadlag/replicate_mimic.py; sim/leadlag/replicate_m10.py). Not "
     "taken: every error as a failure of a method, or the rows of a failed block left out.",
     "can change the failure counts of the tables in a dataset with a failure and, through them, the counts that "
     "sim.switch_register entries 4 to 6 read, where a failure counts as the keys state; an error of the code that "
     "raises one of these errors in the global-test or mimic modules would show as failures and not stop the run, and "
     "the failures by method and status are rows of sim_leadlag_diagnostics.csv; written before the C2 simulation run "
     "started"),
    # sim/leadlag/tables.py: summary tables
    ("int_c2_metrics_1", "module_design",
     "sim.leadlag_metrics, 'the rejection rate of the null theta = 0 at 0.05, labelled by its truth' and 'of the r_res "
     "truth by the M12 interval', with leadlag.secondary_estimands, 'It gives the null of r_res and of theta_P without "
     "within-cell coupling': the decision of an M6 or M12 row is that 0 lies outside its percentile interval, the "
     "limits belonging to the interval, without a p-value, so the rejection of theta = 0 by M6 is the non-coverage of "
     "0; the decisions of M11 and M12 are no tests of theta = 0 and stand under quantities of their own "
     "(rejection_m11_theta, rejection_m11_rres, rejection_m12_rres): in M_unrel, the one mechanism without within-cell "
     "coupling, they are labelled as sizes, and in every other cell as rejection rates against the common-driver "
     "surrogate or as call rates of r_res != 0, without a Bradley label; the metric of M12 is the non-coverage of the "
     "r_res truth (sim/leadlag/replicate_core.py; sim/leadlag/tables.py). Not taken: the M11 and M12 decisions under "
     "the rejection of theta = 0 with the labels of the mechanism, which would call a rejection under coupling a size "
     "in M_ident and M_flat.",
     "can change the quantity under which the M11 and M12 rates stand and their labels, and what the rejection rows of "
     "M6 hold; no count and no rule; written before the C2 simulation run started"),
    ("int_c2_metrics_2", "module_design",
     "sim.leadlag_metrics, 'size against H0_sym (M_ident), size against H0_shuf (M_flat, in the designs in which it "
     "holds: core and ofat1-ofat7; elsewhere a call rate), against 'no delay' (M_aff and the Hill links) and against "
     "the common driver (M_unrel); power for the delays and kinetics', 'label (the Bradley label of "
     "shared.bradley_rule with the class wording of sim.replicate_policy, where this key assigns one)' and 'Every rate "
     "carries its Monte Carlo interval and design effect (sim.leadlag_mc_ci) and a Bradley label': a Bradley label, "
     "with the probability of the label 'calibrated' at size 0.05 next to it, is given to the rejection rows of "
     "M_ident, of M_flat where its rates are sizes, of M_aff, M_hill02, M_hill08 and M_unrel, for theta_P, theta_S, "
     "the D of M1 and M2 and the statistic of M13, and to the pooled delay-0 rows of a mimic design; the non-coverage "
     "rows carry the label of shared.coverage_rule read on the non-coverage scale, except M_flat where its rates are "
     "call rates; power, call rates, type-S rates, shares, the rejection of Delta_half = 0 (whose truth is not 0 under "
     "a Hill link) and the rejection of the truth at the smaller levels carry no label; on the two-group placebo the "
     "rejection of 0 is labelled a size for unadjusted curves only; the probability next to a label is computed at the "
     "Korn-Graubard effective size rounded half up (sim/leadlag/tables.py, label_columns). Not taken: a label on every "
     "rate, which would print 'anti-conservative' next to a power.",
     "can change which rows have a label, among them the rows that the macros wLlShuffleUnrel, wLlShuffleUnrelSigmoid "
     "and wLlShuffleUnrelPulse read; no rate; written before the C2 simulation run started"),
    ("int_c2_metrics_3", "module_design",
     "sim.leadlag_metrics, 'bias and RMSE of theta_hat, theta_S, tau_hat, Delta_half and r_res against the primary "
     "truth; the smoothing bias (primary minus secondary truth)', with shared.mc_interval: the dataset is the "
     "replicate: the mean error and the mean squared error are taken per dataset over the pairs of the row and then "
     "over datasets, with the interval of a mean of per-replicate values, the RMSE and its limits being square roots, "
     "the lower one not below 0; bias and RMSE of theta are against the oriented truth s_hat A*, the estimand of s_hat "
     "A_hat, and a second pair of rows is against theta_true = s_true A*; in the core and one-factor designs the "
     "errors are those of the point estimates, in a mimic design those of the M7, M8 and M9 estimates; a pair without "
     "a truth at a window is left out and counted (sim/leadlag/tables.py). Not taken: one mean over all pairs and "
     "datasets, or the error against theta_true only.",
     "can change the value and the limits of a bias or RMSE row when datasets differ in their number of screened "
     "pairs, and which truth the first pair of rows is judged against; no rule reads them; written before the C2 "
     "simulation run started"),
    ("int_c2_metrics_4", "module_design",
     "sim.leadlag_metrics, 'the median V_M7/V_M6; the mean shift of theta_hat from oracle to gene-split and from "
     "gene-split to in-sample': the ratio of a pair is V_M7 of the donor halves over V_M6 at the same window and mode, "
     "missing where M7 is not estimable or V_M6 is 0, and the row is the median over pairs and datasets with the "
     "percentile interval of that median over 2,000 resamples of datasets; a shift is the difference of the oriented "
     "estimates of theta_P of the two modes (in a mimic design the M7 estimates), each mode with its own s_hat, joined "
     "on dataset, pair, window and library, averaged per dataset and then over datasets; its screened rows hold the "
     "pairs that are in the primary pair set in both modes (sim/leadlag/replicate_mimic.py; sim/leadlag/tables.py). "
     "Not taken: the ratio of the mean variances, or the shift of the unoriented asymmetry.",
     "can change the values of these descriptive rows, which no rule reads; written before the C2 simulation run "
     "started"),
    ("int_c2_metrics_5", "module_design",
     "sim.leadlag_m10, 'power at level 0.05 and at level shared.alpha / 2', 'coverage of each dataset's DiD truth "
     "(primary) and of the cell mean (secondary)', 'the evaluable share of pairs' and 'The M10 size claim is stated as "
     "'not shown to be anti-conservative' (Clopper-Pearson lower limit <= 0.075)': the rejection at 0.025 reads the "
     "stored p-value of the test at 0.05; the rows of M10_TF, M10_pair, M10u and the intervals take the class of their "
     "cell and mode, D in the gene-split mode and P in the oracle mode; the claim column reads 'not shown to be "
     "anti-conservative' when the lower limit is <= 0.075 and 'anti-conservative' otherwise, on the rows of a null "
     "cell at level 0.05; the coverage rows count a dataset without a truth as untestable; the truth of the cell mean "
     "is the mean of the truths over the stored datasets of the cell, mode and window; the evaluable share is the "
     "pairs with both genes screened over the pairs of the graph, a mean over datasets, and a second quantity gives "
     "the share of pairs in the statistic (sim/leadlag/tables.py, m10_rows). Not taken: class D for the M10 rows only, "
     "or the share of pairs in the statistic as the evaluable share.",
     "can change the wording of the labels of the M10_TF, M10_pair and M10u rows ('calibrated' is printed in classes C "
     "and D only) and which share a table prints; the rows that the macros of the key read are as the key names them; "
     "written before the C2 simulation run started"),
    ("int_c2_metrics_6", "module_design",
     "sim.leadlag_metrics, 'per dataset, the donor-rule outcome with the per-tertile minimum scaled by n/N_L, and the "
     "AUC-flagged and state-flagged halves' and 'the deciles of detection and R2_t of the ordering genes', with "
     "leadlag.donor_rule and leadlag.half_state_min: a donor meets the rule when each tertile of u holds at least 20 n "
     "/ N_L of its cells, not rounded (4.97 cells at n = 7,900 and N_L = 31,779), n being all cells of the dataset, "
     "and the rule passes with 8 such donors; a half is state-flagged when it holds fewer than 20 cells of the root or "
     "of the terminal pseudo-state, the cells in neither being no state and the minimum of 20 not being scaled; the "
     "detection of an ordering gene is its share of all n cells with a nonzero count, and its R2_t is that of x under "
     "the library of the analysis, donor-adjusted at h = 0.05 along the mode's u; the deciles are the 10% to 90% "
     "quantiles by linear interpolation (leadlag/pipeline.py, run_diagnostics, half_composition; "
     "sim/leadlag/replicate_core.py; sim/leadlag/replicate_mimic.py). Not taken: a rounded minimum, a third state of "
     "the cells between root and terminal, a state minimum scaled by n / N_L, or the R2_t of the ordering expression.",
     "can change the donor-rule outcome of a dataset, the number of state-flagged halves and the fidelity rows of "
     "sim_leadlag_diagnostics.csv; diagnostics that no rule reads, the roles of the lineages being those of the "
     "reference run; written before the C2 simulation run started"),
    ("int_c2_mc_interval_1", "module_design",
     "shared.mc_interval, 'untestable replicates and method failures (failed fit, non-finite statistic) are counted "
     "and reported next to the rate', with sim.leadlag_mc_ci, 'several pooled tests per dataset: the Clopper-Pearson "
     "interval at the Korn-Graubard effective size of shared.mc_interval': in the summary tables a test is a decided "
     "row with an outcome; a row with another status is a failed test, left out of x_r and m_r and summed in a column "
     "of its own, except a row with the status 'untestable' (row int_c2_run_rules_1), which is neither; R is the "
     "number of stored datasets r < R on which the method of the row runs (those of the first 100 for M6, M3 and the "
     "placebo of a mimic design), n_decided the datasets with at least one test and n_untestable those with neither a "
     "test nor a failed test of the row; a failed row is counted in the table rows whose selection it passes: the "
     "planned rows of a mode without a full-data run carry no screen outcome (in a mimic design no truth either), so "
     "they are failed tests of a rate over every pair that needs neither and of no rate over the screened pairs, where "
     "their dataset counts as untestable, and every row with another status than 'decided' is counted by method and "
     "status in sim_leadlag_diagnostics.csv; in sim_leadlag_m10.csv, with one test per dataset, the rate is n_events / "
     "(n_decided - n_failed); the switch tables count as the rules do (row int_c2_switch_inputs_1), so the "
     "non-coverage of the pool in sim_leadlag_mimic.csv and the rate of the rule differ when a pair or a run failed; "
     "the rows of sim_leadlag_mimic.csv that mirror a cell of sim.switch_register entries 5 and 6 (the non-coverage in "
     "the gene-split mode over the screened pairs under the reference of the method) print the failed tests and the "
     "untestable datasets of the switch table, the tests of a failed run by design membership included (row "
     "int_c2_switch_inputs_2), next to a rate over the decided tests (sim/leadlag/tables.py). Not taken: a failed test "
     "counted as an event in the summary tables.",
     "can change the rate and the limits of every summary row with a failed test; the macros of the rules read the "
     "outcomes of the rules, not these rows; written before the C2 simulation run started"),
    ("int_c2_mc_ci_1", "module_design",
     "sim.leadlag_mc_ci, '2,000 resamples of datasets, each dataset's tests and events together; stream <cell "
     "label>.mcboot.<table> of sim.streams': the table token is the name of the table without its prefix (core, ofat, "
     "mimic, tier2, size_formula), and the cell id is that of the row (profile=<p>,mechanism=<m>; mechanism=M_flat; "
     "profile=pooled,mechanism=<m>; pool=delay0; pool=landmark; pool=all on the placebo); the resampled datasets are "
     "the R datasets of the row in the order of the replicates, a dataset without a test included as such, and the "
     "rows of a cell with the same datasets use the same resamples; a resample without a test gives no interval "
     "(sim/leadlag/tables.py; sim/leadlag/design.py, mcboot_label). Not taken: a resample of the datasets with a test "
     "only, or other names for the pooled cells.",
     "can change the bootstrap limits printed next to the Korn-Graubard limits and the profile rule of row "
     "int_c2_core_1; no rule input, the rules reading Korn-Graubard limits; written before the C2 simulation run "
     "started"),
    ("int_c2_core_1", "module_design",
     "sim.leadlag_core, 'is given on the profile-pooled cell (800 tests) only when the dataset-bootstrap 95% interval "
     "of the difference between the two profiles' rates contains 0; otherwise each profile's rate is reported with its "
     "interval and labelled 'profile-dependent'', with sim.leadlag_metrics, 'the column profile_dependent': in the "
     "core, the one-factor designs and the core design of Tier 2 every rate row of a mechanism with profiles has a "
     "pooled row over the tests of both profiles; the two profile rows and the pooled row carry the difference of the "
     "two rates with its interval over 2,000 resamples of datasets, both profiles of a dataset together, and the "
     "column profile_dependent; a profile row keeps its own Bradley label, as the macros of sim.leadlag_metrics read "
     "it, 'profile-dependent' being the column and not a word in the label; the pooled row has a label only when the "
     "interval contains 0, and none when there is no interval; the mimic table has no profile-pooled rows "
     "(sim/leadlag/tables.py, profile_contrast). Not taken: the word 'profile-dependent' in the label of the profile "
     "rows, or the rule on the rejection rows only.",
     "can change the label of a pooled row, which the macro wLlShuffleUnrel reads; written before the C2 simulation "
     "run started"),
    ("int_c2_replicate_policy_1", "module_design",
     "sim.replicate_policy, 'label that would read 'unclear' reads 'not resolved at R = <R>'' and 'for a pooled rate, "
     "the decided replicates summed over the cells or units it pools', with sim.leadlag_mimic, 'Every row of "
     "mimic_B_plasma and fullmimic_B_plasma outside the named and veto cells of the C2 rules is class X': the R "
     "printed in a label is the number of datasets with a decided test of the row; the class of a row is X in the "
     "core, one-factor and mimic designs, except D for the non-coverage rows that a rule reads (gene-split mode, "
     "screened pairs, the reference of the method, adjusted curves: M7 in the delay-0 pool and its 8 cells of "
     "mimic_B_plasma and in the pool of fullmimic_B_plasma, M8 in the landmark pool and its 4 pulse cells), and in the "
     "global-test design D in the gene-split mode and P in the oracle mode (sim/leadlag/design.py, row_class; "
     "sim/leadlag/tables.py). Not taken: the planned R of the design in the label.",
     "can change the text of a label when a dataset has no decided test, and 'calibrated' against 'within the band at "
     "R = <R>' for the class-D rows; written before the C2 simulation run started"),
    # sim/leadlag/tables.py, sim/leadlag/rules.py: the switch tables and the switching rules
    ("int_c2_switch_inputs_1", "module_design",
     "sim.leadlag_switch_inputs, 'per (entry, cell id, candidate Lambda, dataset r), the integer counts x_r (events, a "
     "pair that is not estimable counting as an event) and m_r (decided tests), and the failures among them', with "
     "sim.leadlag_metrics, '(n_events + n_failed) / n_tests', and sim.switch_rules (ii): in the pooled companion table "
     "m is the number of tests of the cell in the dataset, pairs with a decision plus failed pairs (a pair with a "
     "decision and no truth is no test: row int_c2_switch_inputs_3); x the pairs with a decision that are not covered, "
     "a pair that is not estimable counting; n_failed the failed pairs, inside m and outside x; a rule counts x + "
     "n_failed events among m tests, a failed pair being an event, with the Korn-Graubard interval over datasets; "
     "every stored dataset has a line, with m = 0 when it has no test; the cell ids are pool, <mechanism>.<profile> "
     "and fullmimic in entry 5 and landmark_pool, <mechanism>.pulse and landmark_sigmoid in entry 6; in entry 4 the "
     "input table has a named line per cell and window and a veto line per null cell, and the paired table one line "
     "per cell, dataset and window with the decision and a failure flag (sim/leadlag/tables.py, pooled_switch_rows; "
     "sim/leadlag/rules.py, pooled_cell). Not taken: m without the failed pairs, or failed pairs left out of both "
     "counts.",
     "can change the rate and the limits that sim.switch_register entries 5 and 6 read whenever a pair failed; the "
     "tables module and the rules module follow the same reading, and the reader of the rules refuses counts that "
     "contradict it; written before the C2 simulation run started"),
    ("int_c2_switch_inputs_2", "module_design",
     "leadlag.m7_calls_rule, 'pooled over the focal pairs of M_ident, M_aff, M_hill02 and M_hill08 (both profiles; 64 "
     "pairs per dataset) that pass leadlag.evaluability_screen', and leadlag.theta_s_rule, with sim.switch_rules (ii), "
     "'a testable replicate in which the less protected option failed for any other reason (failed fit, non-finite "
     "statistic) counts as an event', silent on a dataset whose full-data gene-split run failed: such a dataset has M7 "
     "rows without a screen outcome and no M8 row, since no class was estimated; its delay-0 pairs are counted by "
     "their design membership as failed tests, 64 in the delay-0 pool (8 in each mechanism and profile cell) and, for "
     "the landmark pool, its 32 delay-0 pairs with a pulse design TF (8 in each pulse cell, none in the reported "
     "sigmoid cell); a single pair whose M7 or M8 value is not finite keeps its screen outcome and is a failed test of "
     "its pool (sim/leadlag/replicate_mimic.py; sim/leadlag/tables.py, pool_counts). Not taken: the dataset left out "
     "of the rule, or only its expected screened share counted.",
     "can change the inputs of sim.switch_register entries 5 and 6 if a full-data gene-split run fails: 64 events per "
     "such dataset in entry 5 and 32 in entry 6, towards the protected value; written before the C2 simulation run "
     "started"),
    ("int_c2_switch_inputs_3", "module_design",
     "sim.leadlag_switch_inputs, 'the integer counts x_r (events, a pair that is not estimable counting as an event) "
     "and m_r (decided tests)', with leadlag.m7_calls_rule, 'the non-coverage of the oriented truth "
     "(sim.leadlag_truth) by the M7 95% interval', and leadlag.theta_s_rule, 'the non-coverage of the oriented theta_S "
     "truth (sim.leadlag_truth, primary) by the M8 95% interval', silent on a pair of a pool that has a decision and "
     "no truth at the window (a truth curve tied on a grid: row int_c2_truth_3): such a pair can be neither covered "
     "nor not covered, so it is no test of the rule; it is outside m_r and x_r, is no failure, and is counted per "
     "dataset in a column n_no_truth of the pooled companion table, which no rule reads; the non-coverage rows of "
     "sim_leadlag_mimic.csv leave the same pairs out (sim/leadlag/tables.py, pool_counts). Not taken: the pair inside "
     "m_r, where it can never be an event and so counts as covered, or the pair counted as a failed test.",
     "can change the rate and the limits that sim.switch_register entries 5 and 6 read only in a dataset in which a "
     "screened delay-0 pair has no truth at the window, which needs a truth curve tied on a grid of that window; "
     "inside m_r such a pair would lower the non-coverage, away from the protected value; written before the C2 "
     "simulation run started"),
    ("int_c2_lambda_rule_1", "module_design",
     "leadlag.lambda_rule, 'the 2.5% percentile of min_c P_c(L') - min_c P_c(0.10) over 2,000 resamples of datasets "
     "with replacement within each cell' and '(the 97.5% percentile of the paired difference over the same "
     "resamples)', on the streams switch.leadlag_lambda.<L'>.mcboot: each candidate L' has one generator on its "
     "stream, whose label writes the window by its shortest decimal (0.05, 0.2); resample b draws, for each of the six "
     "cells in the order H0_null, H0_late, H0_select, H1_0.02, H1_0.05, H1_0.10, n indices with replacement into the n "
     "datasets of the cell in the order of the replicates; a drawn dataset carries both of its decisions, at L' and at "
     "0.10, so a paired difference is computed on the same datasets; resample b serves condition (a) and condition "
     "(b); within a resample the minimum over the alternative cells is taken at each window separately "
     "(sim/leadlag/rules.py, resampled_sums, lambda_candidate). Not taken: all resamples of one cell before the next "
     "cell, the label 0.20 as the key prints the candidate, or separate draws for the two windows.",
     "can change the limits of conditions (a) and (b) within the noise of the resampling, and app.leadlag_lambda only "
     "when a limit lies at its threshold; written before the C2 simulation run started"),
    ("int_c2_lambda_rule_2", "module_design",
     "leadlag.lambda_rule, 'with a 95% lower limit of the paired difference > 0', 'by less than 0.025' and 'If both "
     "candidates qualify, the one with the larger lower limit in (a) is chosen (ties go to 0.05)': the percentiles are "
     "those of the 2,000 resampled values by linear interpolation between order statistics, the rule of every "
     "percentile interval of C2; (a) holds when the 2.5% value is > 0 and (b) in a null cell when the 97.5% value is < "
     "0.025, both strictly, the thresholds being the literals 0.075, 0.025 and 0.05; a rate difference is one division "
     "of a whole-number difference by the n of the cell; the veto reads the rate at L' alone, rejections plus failures "
     "over all datasets of the cell, with its Clopper-Pearson lower limit > 0.075; conditions (a), (b) and the veto "
     "are computed and written for both candidates in every case; 0.20 is chosen only when its lower limit in (a) is "
     "strictly the larger (sim/leadlag/rules.py, lambda_window). Not taken: order statistics without interpolation "
     "(the lower one for a lower limit, the upper one for an upper limit), which is more protective.",
     "can change app.leadlag_lambda at a threshold only: the resampled gains are multiples of 1/200 and the rate "
     "differences multiples of 1/1,085, so an interpolated percentile can lie between two attainable values; written "
     "before the C2 simulation run started"),
    ("int_c2_switch_rules_1", "module_design",
     "sim.switch_rules (ii), 'a named or check cell whose decided fraction n_decided / R is below 0.5 fails the rule', "
     "with sim.leadlag_metrics, 'a row of the entry whose role is named has n_decided below half its R', "
     "sim.replicate_policy, 'a switching rule reads replicates r < R of its rows', and the rule keys of "
     "sim.switch_register entries 4 to 6, for rows that are absent or incomplete: a named cell below the decided "
     "fraction makes its entry 'unevaluable' with the protected value, the word of the metrics key, while its line "
     "keeps the pass or fail of its own criterion; entry 4 is unevaluable when one of its six cells has no line, lacks "
     "a window or lists different datasets at the three windows, and the resampling is then not made; a veto cell "
     "without any line at the chosen window makes its rule unevaluable, as an absent named cell does; a veto cell "
     "without an interval (no test, or fewer than 2 datasets with a test) does not veto, and a named cell without an "
     "interval does not pass; every line of a companion table is read, R being the number of stored datasets and not "
     "compared with the R of the register; when entry 4 is unevaluable entries 5 and 6 read the lines at 0.10, and "
     "entry 6 gives 'tested' only if entry 5 gives 'calls' (sim/leadlag/rules.py, evaluate). Not taken: 'evaluated' "
     "with a failed cell below the decided fraction, an absent veto cell that does not veto, or a rule left "
     "unevaluable when R differs from the design.",
     "can change a setting on incomplete or malformed tables only, towards the protected value, and the outcome word "
     "that the status macros read; on the complete tables of the run nothing; written before the C2 simulation run "
     "started"),
    ("int_c2_tier2_1", "module_design",
     "sim.leadlag_tier2, 'the core design at n = 10,000, R = 50 (core_n10000), with the core's methods in the oracle "
     "and gene-split modes', 'all 6 distinct donor halves and 50 cell halves, R = 100, with the methods of the mimic "
     "designs' and 'fullmimic_mono_macro: the fullmimic design for mono_macro', for which the key states no R: the "
     "registered designs are read as follows, none of them running without an author's decision (row dev_c2_tier2): "
     "core_n10000 is a one-factor change of the core, with the parameter sets of the core, its own kappa and every "
     "method of the core in the two modes, M5 and M3 at h = 0.025 and 0.10 included; mimic_AT2_AT1 draws its own sets "
     "and runs M7, M8 and M9 on its 6 donor halves and M7c on its 50 cell halves; fullmimic_mono_macro takes the sets "
     "of mimic_mono_macro at n = N_L = 18,641 with R = 100, 100 donor halves and M7, M8 and M9 only "
     "(sim/leadlag/design.py, DESIGNS). Not taken: gene draws of its own for core_n10000, no M7c arm for "
     "mimic_AT2_AT1, or R = 50 for fullmimic_mono_macro.",
     "can change Tier 2 rows only, which no rule reads; the R of fullmimic_mono_macro is a reading of this code and "
     "not a figure of the key, to be stated with the decision that lets Tier 2 run; written before the C2 simulation "
     "run started"),
]

# Departures from the keys in the C2 code: two parts of the simulation that are not built in this round, the
# process clauses that are not implemented (point (2) of proc_after_f1), by key, a cell name, two numerical
# procedures, the added tables and the inputs table
DEVIATIONS = [
    ("dev_c2_plasmode", "module_design",
     "sim.leadlag_plasmode, with its clauses in sim.leadlag_inputs, sim.leadlag_metrics, sim.leadlag_mc_ci, "
     "sim.leadlag_streams and sim.leadlag_compute: the plasmode spike-ins on the real lineages are not part of this "
     "round of the C2 simulation, and nothing of them is built. They read real counts of single transcription factors, "
     "one gene at a time, and need 'the monotonicity classes of each lineage's screened TFs from the design_sets "
     "output', curve classes of the real TFs that no stage has computed. No switching rule reads the plasmode ('one "
     "real geometry per lineage, no switching rule names it and no calibration claim is made'). No table "
     "sim_leadlag_plasmode.csv is written, so the macros of sim.leadlag_metrics that read it take the values of an "
     "absent table (the status 'deferred'); the multiplicity J_L of each lineage stays a value of "
     "sim_leadlag_design_scalars.csv.",
     "departs from the content of one design key: the minimal detectable delay on the real geometries is not measured "
     "in this round; whether the plasmode is run later is the author's decision; no rule, no setting and no other "
     "table changes; written before the C2 simulation run started"),
    ("dev_c2_tier2", "module_design",
     "sim.leadlag_tier2, 'count-split: the core design with NB counts and with Poisson counts (countsplit_nb, "
     "countsplit_pois), in the count-split and gene-split modes' and 'Tier 2 runs only after every Tier 1 design is "
     "complete and after an author decision row', with the count-split mode of sim.leadlag_pseudotime_modes: the "
     "count-split mode and its two designs are not built, and the stream suffix .split is not used; the registry holds "
     "the three Tier 2 designs that are parameter changes of built designs (core_n10000, mimic_AT2_AT1, "
     "fullmimic_mono_macro; row int_c2_tier2_1), which the commands run only when Tier 2 is named; no Tier 2 design "
     "runs without the author's decision, which is then a dated decision of module after_f1.",
     "a part of Tier 2 is not built: no count-split result can be reported unless the mode is added; Tier 1, the rules "
     "and their settings do not change; written before the C2 simulation run started"),
    ("dev_c2_compute", "module_design",
     "sim.leadlag_compute with sim.cut_order and sim.budget; not implemented under row proc_after_f1: the 'Timing "
     "probe after F1, before the first replicate of any C2 design', its decision row, the projection against the cap "
     "and the reductions (1) to (4): no reduction is applied, and every design and method runs at the R of its design "
     "key (the R = 50 that sim.leadlag_core and sim.leadlag_ofat state after a reduction does not arise). The cost is "
     "measured, not projected: a trial run of the first replicates of a design in a scratch folder measures wall "
     "times, and a command sums the wall seconds stored with the replicates and the seconds of the calibrations, in "
     "process-hours, and prints the total of Tier 1 next to the 68.2 CPU-h of the key, with a projection for the "
     "replicates still to run; nothing is compared or decided by code. 'one heavy process': the run uses two processes "
     "of two threads, each taking the replicates of its residue class, which shared.max_heavy_processes allows; a "
     "process replaces itself with a fresh one after 150 replicates or above a peak memory of 6 GiB, which changes "
     "wall times only.",
     "enforcement by code, and the number of processes: every replicate count is that of its design key, so no "
     "simulated number or table changes (the draws of a replicate do not depend on the process that runs it); one "
     "process-hour is 3,600 wall seconds of one process whatever its threads, so the figure printed is not CPU time; a "
     "reduction or a cut would be an author's decision and a dated decision of module after_f1; written before the C2 "
     "simulation run started"),
    ("dev_c2_run_rules", "module_design",
     "sim.run_rules, with the same clauses of sim.leadlag_metrics, sim.leadlag_dgp and sim.leadlag_streams; not "
     "implemented under row proc_after_f1: (i) 'the tables command refuses an incomplete block': the tables command "
     "summarises the replicates r < R that are stored and lists the designs and cells short of their R; called for "
     "every Tier 1 design it writes the tables and, once the designs that the rules read (the six cells of the global "
     "test, mimic_B_plasma and fullmimic_B_plasma) hold their R, the outcomes of the rules, whatever else is stored; "
     "while one of them is short it writes no outcome of a rule, unless an option asks for the outcomes, in which case "
     "every line of the outcomes file says that it was written from an incomplete run; called for a selection of "
     "designs it writes the tables of the selection into a folder that the call names, never into the folder that "
     "holds the tables of all designs, and no outcome of a rule; the command that evaluates the rules alone follows "
     "the same conditions and takes no selection; (ii) the content SHA-256 of each cell's replicate records and their "
     "canonical CSV form (the tables are plain CSV), and the timing file 'read only after its block completes': the "
     "records of a design are one store, its cells sharing its datasets (one store per cell in the global-test "
     "design); wall time and peak memory are stored with the records, the progress line of a replicate shows its "
     "label, index and wall seconds, and two commands show at any time the replicates stored and the wall times, never "
     "a decision, p-value, estimate or rate; (iv) the simulation stage does not call freeze_guard('F1'); (v) 'the only "
     "simulation output read before a block completes': before the run, timing-only datasets gave wall times, memory "
     "and counts of record lines and, in the global-test design, structural counts (genes that pass the screen, pairs "
     "in the statistic, levels of the ladder) and one-gene and ordering quantities; a trial run of the first "
     "replicates of a design uses their replicate streams, and one trial of two replicates of a one-factor design and "
     "of the six cells of the global test ran in a scratch folder to try the commands: of it only the lines that the "
     "commands print were read (calibration counts, wall seconds, replicates stored), its records stayed unread in "
     "that folder, which was removed, and the run draws the same datasets again.",
     "enforcement by code, no statistic: no simulated number, table value or rule changes; that no summary table is "
     "read before a design is complete rests on the order in which the commands are given, while the outcomes of the "
     "rules are held back by the commands; wall times of replicates are seen before a design is complete, and the "
     "manuscript states that enforcement by code stopped at F1; clause (vi) holds, no command running a replicate "
     "index at or above R; the number of processes of the run is stated in row dev_c2_run_platforms; written before "
     "the C2 simulation run started"),
    ("dev_c2_switch_outcomes", "module_design",
     "sim.switch_register (input_tables, companion_tables, r_check, outputs) with sim.switch_rules (v), "
     "sim.leadlag_switch_inputs, sim.leadlag_mc_ci, leadlag.lambda_rule, leadlag.m7_calls_rule and "
     "leadlag.theta_s_rule; not implemented under row proc_after_f1: the content SHA-256 of the records and of the "
     "companion tables in sim_leadlag_switch_inputs.csv, and the canonical CSV form (the tables are plain CSV); the "
     "refusal of a line whose replicate count, range or hash differs and of a line of another Lambda (an absent or "
     "short cell is read as in row int_c2_switch_rules_1, and entries 5 and 6 select the lines at the chosen window); "
     "'the limits that a C2 switching rule reads are computed by 'decisions switches'' and 'switch_outcomes.csv, the "
     "rows of entries 4, 5 and 6 of sim.switch_register (written by 'decisions switches' in every outcome)': entries 4 "
     "to 6 are evaluated by the rules module of the simulation (sim/leadlag/rules.py), called by the tables command "
     "and by a command of its own, on the three switch tables of the tables folder, entry 4 first and entries 5 and 6 "
     "at its value, and written to sim_leadlag_switch_outcomes.csv, which the macros of sim.leadlag_metrics then read "
     "in place of switch_outcomes.csv; that file has columns of its own (the counts, the rates without failures and "
     "without pairs that are not estimable, the design effect, the reason of an unevaluable outcome) and lacks the "
     "low-resolution and low-protection flag columns, the input SHA-256, the decision rows switch.<app key> and "
     "--check; the resamples of entry 4 are drawn by that module on the streams of the key, and every Korn-Graubard "
     "and Clopper-Pearson limit is computed by it from the counts of the companion tables; the operating "
     "characteristics printed are those that are a function of the counts as run (binomial arithmetic at the effective "
     "sizes as run), and the figures of entry 4 that rest on the joint law of the decisions at two windows are not "
     "computed again, the realised paired counts being printed in their place.",
     "enforcement by code only: the criteria, the replicates read and the limits are those of the keys, so no setting "
     "changes; the binomial figures equal those of the register at the sizes of the design; the outcomes are those of "
     "the switch tables as last written, so the last tables command is the one given for the complete Tier 1; written "
     "before the C2 simulation run started"),
    ("dev_c2_m10_cell_names", "module_design",
     "sim.leadlag_m10, 'H1_0.02, H1_0.05 and H1_0.10', with sim.leadlag_streams, 'per replicate "
     "sim.leadlag.m10.<cell>.rep<rrrr>', and sim.streams: the three alternative cells are stored and seeded under the "
     "names H1_002, H1_005 and H1_010, because the label grammar takes no full stop in a cell name (sim/labels.py); "
     "the labels of their datasets and of every draw on them (sim.leadlag.m10.H1_002.rep<rrrr> and its suffixes) and "
     "the names of their record stores carry these names; the tables and the outcomes of the rules print the names of "
     "the keys, and every function accepts either (sim/leadlag/design.py, M10_CELLS).",
     "changes the seeds of the three alternative cells against labels with the names of the keys, which the grammar "
     "does not allow; the law of every dataset and the name of a cell in every table are those of the keys; written "
     "before the C2 simulation run started"),
    ("dev_c2_exact_expectations", "module_design",
     "sim.leadlag_truth, 'the NB(size 5) pmf, summed up to its 1 - 1e-10 quantile', with sim.leadlag_dgp, 'a_g is "
     "solved by bisection for the expected detection p_g (closed-form NB zero probability)': the truths and the "
     "calibration read the expectations of x and of x^2, given the mean count and the library, from a tabulated form "
     "and not from the truncated sum: the nodes of the table are the full expectations over the count law, obtained "
     "from the generating function of the negative binomial law through an integral identity for the logarithm, and "
     "the values between nodes come from six-point interpolation on a grid in the logarithms of the library and of the "
     "mean count; the truncated sum of the key is kept as a function and is the reference of the tests; inside the "
     "bisection for a_g the zero probability is read from a table of the same kind, and the detection that is recorded "
     "is the closed form. Reason: the calibration tests b = 10 for every gene, where mean counts reach 1e5 and more "
     "and the truncated sum has millions of terms. The table differs from the truncated sum by at most 1.8e-9 in E[x] "
     "and 3.1e-8 in E[x^2] for mean counts up to 1e5 and libraries from 100 to 1e6, the mass that the sum leaves "
     "beyond its quantile; the tests ask for 1e-8 and 1e-7 over mean counts from 1e-9 to 1e6 and libraries from 10 to "
     "1e7; the table read of the zero probability differs from the closed form by less than 1e-12 "
     "(sim/leadlag/expect.py, moments, direct_moments, calibrate). A library outside [10, 1e7] is an error, and the "
     "generator does not clip.",
     "a change of the numerical procedure, not of a quantity: truths and calibrated parameters differ from those of "
     "the truncated sum by less than 5e-8, below every printed digit; no table value, label or rule changes; written "
     "before the C2 simulation run started"),
    ("dev_c2_donor_rule_outcome", "module_design",
     "sim.leadlag_switch_inputs, 'It reads the donor-rule outcome from the design_lineages.csv of "
     "shared.s1_reference_run, by its hash in sim_design_inputs.csv', with sim.switch_register "
     "(order_and_dependencies) and leadlag.m7_calls_rule (i): the rules module reads no pinned file; the donor-rule "
     "outcome is a constant of the module with the figures that shared.s1_reference_run, sim.leadlag_mimic and "
     "leadlag.m7_calls_rule state (B_plasma passes with 11 of 16 donors; mono_macro with 6 of 12 and AT2_AT1 with 2 of "
     "4 are under M7c), so clauses (ii) and (iii) are evaluated for B_plasma only and the two other lineages are "
     "'descriptive'; the same outcome is a value of sim_leadlag_design_scalars.csv, which the inputs command writes "
     "from the pinned design table (sim/leadlag/rules.py, DONOR_RULE).",
     "enforcement by code: the outcome is that of the reference run as the keys state it, so no setting changes; it is "
     "not read again by its hash when the rules are evaluated; written before the C2 simulation run started"),
    ("dev_c2_tables", "module_design",
     "sim.leadlag_metrics, the list of the summary tables (sim_leadlag_core.csv, sim_leadlag_size_formula.csv, "
     "sim_leadlag_m10.csv and sim_leadlag_plasmode.csv), with sim.leadlag_switch_inputs for the three switch tables "
     "and sim.leadlag_m10, 'The in-degree distribution of the simulated graph is reported against that of all screened "
     "E2 pairs': the tables command writes further tables under the pattern sim_leadlag_*.csv of the key: "
     "sim_leadlag_ofat.csv (the one-factor designs, with the columns of the core table), sim_leadlag_mimic.csv (the "
     "mimic and full-size designs: the pools and cells of the rules, the modes, the two-group placebo, the references "
     "and the rejection of the truth at 0.005 and 0.001), sim_leadlag_tier2.csv (the rows of a Tier 2 design when one "
     "is named; every table is written, one without a row with its header only, so that no file of an earlier call "
     "stays in its place), sim_leadlag_diagnostics.csv (per design, mode and library the per-dataset diagnostics of "
     "the records: the fidelity quantities, the donor rule, flagged and failed halves, ordering statuses, failures by "
     "method and status, wall seconds and peak memory) and sim_leadlag_m10_indegree.csv (the in-degrees of the "
     "simulated graph against those of all screened E2 targets, written by the calibration command beside the "
     "parameter file of the design and copied by the tables command); the core table has added columns (the library, "
     "the estimand, the side of a test, the profile difference with its limits, the counts of values), and every rate "
     "table the effective size, the bootstrap limits and the probability of the label 'calibrated'; the pooled "
     "companion table of the rules has the added column n_no_truth (row int_c2_switch_inputs_3); no table reports the "
     "number of cells per label that sim.replicate_policy asks of a statement over several cells, the labels being a "
     "column; sim_leadlag_plasmode.csv is not written (row dev_c2_plasmode).",
     "additions, and one table that is absent: no named table changes in the lines and columns that a macro of the key "
     "reads; the calibration counts at a bound and the achieved errors, which the key lists among the fidelity "
     "diagnostics, are in the calibration record of each design and are printed by the calibration command, not in a "
     "table; written before the C2 simulation run started"),
    ("dev_c2_inputs_table", "module_design",
     "sim.leadlag_inputs, 'sim_leadlag refuses to run on an input whose hash differs from sim_design_inputs.csv. Its "
     "first step derives, from these inputs only, the scalars that the sim keys use and that no committed table holds, "
     "and writes them with the input hashes to sim_leadlag_design_scalars.csv', with sim.design_inputs: the table is "
     "written by a command of the simulation, inputs, given before the calibration; it reads the pinned files through "
     "the reader of the pinning stage, which refuses a file whose hash differs, and no further check is made; the "
     "table holds more than the key lists: every scalar that the generator takes, the values copied from the committed "
     "design tables included (N_L, D_L, n_O, D_Kish, the pseudo-state shares, rho_lib, the non-library fractions, the "
     "gap statistic, the donor-rule outcome), the per-donor N_d and the mimic allocation, the size of each gene pool, "
     "the shares q_TF and q_tgt and J_L, each value with its source files, their SHA-256 and its derivation; the "
     "hashes are recorded and nothing compares them; the calibration and the run do not read the table: they need the "
     "per-cell and per-gene arrays, which come from the pinned files through the same reader, so the committed table "
     "is a record of the design scalars and not an input of the run; a second form of the command builds the table "
     "again and compares it with the committed one (numbers to a relative 1e-9, every other field as text). Of the "
     "files that the key lists, halves.parquet, halves_summary.csv, plasmode.parquet and design_edge_sets.csv are not "
     "read: no scalar needs them.",
     "enforcement by code, and the form of a table: no simulated number changes; the table and the arrays hold "
     "one-gene and design quantities only, and no count matrix and no two-gene quantity is read; that the table is a "
     "function of the pinned inputs can be checked with the command, not by a recorded hash; written before the C2 "
     "simulation run started"),
    ("dev_c2_reversal_test", "module_design",
     "leadlag.direction_controls, 'a unit test asserts, exactly on a fixture, theta_P(1 - u) = -theta_P(u) and "
     "theta_S(1 - u) = -theta_S(u) for unadjusted and donor-adjusted curves': the two equalities are asserted bit for "
     "bit on lattice curves that are exact mirror images of each other, and to 1e-12 on curves that are fitted again "
     "along 1 - u, unadjusted and donor-adjusted, with every cell kept off the edges of the 400 bins; two separate "
     "fits add the same terms in another order and round differently, so bit-for-bit equality of theta from two fits "
     "cannot be asserted; a cell whose u lies exactly on a bin edge goes to the upper bin along u and along 1 - u, so "
     "the curve along 1 - u is the mirror image only when no cell lies on an edge (the tests of leadlag/theta.py and "
     "leadlag/pipeline.py).",
     "a test and its tolerance: no estimate, simulated number or table changes; written before the C2 simulation run "
     "started"),
]

# One row written after the run: where and with how many processes the designs ran
AFTER_RUN = [
    ("dev_c2_run_platforms", "module_design",
     "sim.leadlag_compute, 'one heavy process (shared.max_heavy_processes, shared.threads_per_process)', and "
     "shared.max_heavy_processes: the C2 run of 2026-11-27 used two machines. The six cells of the global test (3,855 "
     "datasets) and the nine one-factor designs (900) ran on the development machine (macOS, arm64) in two processes "
     "of two threads; the core (100), mimic_mono_macro (50), mimic_B_plasma (250) and fullmimic_B_plasma (100) ran on "
     "a rented Linux machine (x86-64, 16 virtual cores) in seven processes of two threads, without the machine-load "
     "guard, which reads macOS memory statistics. Both machines ran the code of one commit with Python 3.10 and the "
     "same versions of numpy, scipy, pandas, pyarrow, numba, scanpy, anndata and scikit-learn; the parameter files "
     "were calibrated once on the development machine and copied, the pinned inputs passed the hash check of their "
     "reader on both, and the C2 tests passed on both before the run. No design is split between the machines. The "
     "records of the rented machine (its environment, package list, logs and the hashes of the parameter files) are "
     "kept with the simulation outputs.",
     "where a design ran: every dataset is generated and analysed on one machine, and no statistic or rule is "
     "changed; a dataset regenerated on another platform need not be bit-identical, because the numerical libraries "
     "differ, so the tables of the core and of the three mimic designs are reproduced exactly only on a platform of "
     "the kind they ran on; the rules read the global test from one machine and the mimic designs from the other; "
     "written after the C2 simulation run"),
]
DEVIATIONS = DEVIATIONS + AFTER_RUN


def rows() -> list[dict]:
    return [dict(id=i, date=DATE, status=s, item=it, note=n) for i, s, it, n in INTERPRETATIONS + DEVIATIONS]
