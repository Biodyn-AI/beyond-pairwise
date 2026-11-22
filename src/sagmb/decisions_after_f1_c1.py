"""Decision-log rows of the code of component C1, written after the F1 freeze (part of module ``after_f1``).

The rows record, under the procedure of row ``proc_after_f1`` (module ``after_f1``), what the C1 code does with the
F1 keys (``PRESPECIFIED`` of ``sagmb.common``): the within-unit statistics and the stage-2 analysis
(``sagmb.cond``), the simulator, its calibration, truths, replicate analysis, tables and rules (``sagmb.sim.cond``),
the shared simulation layer (``sagmb.sim.labels``, ``sagmb.sim.store``, ``sagmb.sim.summary``) and the design sets
(``sagmb.data.design_sets``).  Two lists of tuples ``(id, status, item, note)``:

* ``INTERPRETATIONS`` (ids ``int_c1_``): one row per choice that can change a simulated number, a table or a claim,
  where a key allows more than one meaning or is silent.  The item names the key (``section.key``), the words that
  are read, the meaning that the code gives them and the alternative that was not taken; the note says what the
  choice can change.  Some rows state a consequence of a key applied as written on the real design, which the paper
  has to state (rows ``int_c1_taucal_6``, ``int_c1_taucal_7`` and ``int_c1_s3_2``).
* ``DEVIATIONS`` (ids ``dev_c1_``): the sentences of the keys that the C1 code does not follow.  They are the
  sentences that prescribe how the process is enforced by code, which point (2) of ``proc_after_f1`` leaves out,
  grouped by key.  The two scientific departures of C1 were decided by the author and are rows
  ``dev_s5_truth_units`` and ``dev_memento_size_factors`` of module ``after_f1``; they are not repeated here.

Choices that cannot change a number, a table or a claim (names, record and table layouts, file formats, the
organisation of the code, numerical routes that agree to rounding error) are not rows: they are documented in the
docstrings of the modules.  The design quantities that a row states (counts of cells, realised calibration values,
largest reachable effects, true contrasts of a design) come from the calibration and truth steps, which read
design quantities only; no row states a result of a simulation.  Every row is dated ``DATE`` and was written
before any simulation replicate ran.

    python -m sagmb.decisions write after_f1
"""
from __future__ import annotations

DATE = "2026-11-22"

INTERPRETATIONS = [
    # cond/stats.py, cond/unit.py: within-block statistics and the grouped jackknife
    ("int_c1_unit_variance_1", "module_design",
     "cond.unit_variance, 'a delete-group value that is undefined (a gene without variance in the reduced sample) is "
     "dropped': on scales L and L2 a delete-group value is undefined only when it cannot be computed (V-hat not "
     "positive for a gene in the reduced sample; on L2 also a non-positive argument of the logarithm), and the rule "
     "R-hat >= 0.1 of cond.scales is applied to the full block only (cond/stats.py, block_r_scales; cond/unit.py, "
     "pair_z). Not taken: a reduced sample with R-hat < 0.1 for a gene is undefined too.",
     "can change the scale-L jackknife variance, the flagged share and the count of blocks with G' < 10 near the "
     "reliability threshold, hence the scale-L rows of the simulation tables and of the cells that "
     "cond.l_scale_switch reads; written before any simulation replicate ran"),
    ("int_c1_unit_variance_2", "module_design",
     "cond.unit_variance, 'allocated to groups by a seeded random permutation (... group sizes differ by at most 1 "
     "...)': one permutation of the block's cells is drawn and the cells are dealt in that order to the 20 groups in "
     "turn (the i-th cell of the permutation gets group i mod 20), the rule that cond.streams_and_resampling states "
     "for a sub-block, so that a block and its sub-blocks follow one rule (cond/unit.py, jackknife_groups). Not "
     "taken: 20 contiguous slices of the permutation.",
     "can change every jackknife variance within its own Monte Carlo noise (which cells share a group), not its law "
     "and no claim; written before any simulation replicate ran"),
    ("int_c1_unit_variance_3", "module_design",
     "cond.unit_variance, 'floor 1/(n - 3)': n is the number of in-cap cells of the label block whose z it is (of a "
     "sub-block, its own cells), the same on every scale, and the floor is applied after the formula with the G' "
     "defined groups; the value before the floor is kept for D-var (cond/unit.py, jackknife). Not taken: the size of "
     "the reduced samples (about 0.95 n), or the QC cells of the block.",
     "can change every variance at which the floor binds (the alternative moves the floor by about 5%), so the "
     "stage-2 weights and the D-var rows of the floored jackknife; written before any simulation replicate ran"),
    ("int_c1_unit_variance_4", "module_design",
     "cond.unit_variance, 'the block-edge-scale is flagged ...; with G' < 10 the block is ineligible for that edge "
     "and scale (counted)': a block is flagged when its statistic is defined and G' < 20, so the blocks with G' < 10 "
     "are flagged too, and it is eligible when its statistic is defined and G' >= 10; a block whose own statistic is "
     "undefined is neither flagged nor eligible (cond/unit.py). Not taken: a flag only for 10 <= G' < 20, or flags "
     "also for blocks without a statistic.",
     "can change the reported flagged share by scale and detection stratum, no test and no estimate; written before "
     "any simulation replicate ran"),
    ("int_c1_scales_1", "module_design",
     "cond.scales, 'defined only when V-hat > 0 and R-hat >= 0.1 for both genes': V-hat counts as positive when it "
     "exceeds 1e-12 times var(y~), in the full block and in every reduced sample, because V-hat is exactly 0 for a "
     "gene whose only non-zero cell has count 1 and its floating-point sign is then rounding noise (cond/stats.py, "
     "V_HAT_TOL). Not taken: the literal comparison V-hat > 0 in floating point.",
     "can change, in rare low-detection units, whether a delete-group value of scales L and L2 is dropped; it cannot "
     "change the eligibility of a full block, which R-hat >= 0.1 decides; written before any simulation replicate "
     "ran"),
    ("int_c1_scales_2", "module_design",
     "cond.scales, 'L2 (sensitivity) = log(1 + C-hat/(ybar_a ybar_b)) / sqrt(...) under the same eligibility': "
     "besides the eligibility of scale L, L2 is undefined when 1 + C-hat/(ybar_a ybar_b) is not positive, in the "
     "full block and in a reduced sample, which is the case when the two genes are never expressed in the same cell "
     "(cond/stats.py, block_r_scales; sim/cond/replicate.py, l2_deleted). Not taken: such a sample taken at the clip "
     "bound of scale L2.",
     "can change the M2-L2 rows of the S1 cells through units in which the pair is never expressed together (small "
     "units at low detection: such a unit is not L2-eligible, or loses delete-group values) and the L2 sensitivity "
     "of the application; written before any simulation replicate ran"),
    ("int_c1_diagnostics_1", "module_design",
     "cond.diagnostics with cond.unit_variance, 'Bonett-Wright (1 + r^2/2)/(n - 3)': the r of the Bonett-Wright "
     "estimate is the correlation as it enters z, tanh(z) after the clip of cond.scales, on every scale "
     "(cond/unit.py, other_variances; sim/cond/replicate.py). Not taken: the unclipped moment estimate r^L, which "
     "can exceed 1 on scale L.",
     "can change the Bonett-Wright rows of the D-var ratios on scale L (descriptive), nothing on scales O and D, "
     "where the clip does not bind; written before any simulation replicate ran"),
    ("int_c1_eligibility_1", "module_design",
     "cond.eligibility, 'scale L also needs V-hat > 0 and R-hat >= 0.1 for both genes in the label block (raw "
     "counts)': V-hat and R-hat are those of the block's in-cap cells, the cells of the statistic, with the size "
     "factor relative to their median (cond/stats.py, l_quantities). Not taken: all QC cells of the label block, or "
     "the pooled R-hat of the marginals tables.",
     "can change the application's set of L-eligible blocks, no simulated number (a simulated block has no cell "
     "above the cap); written before any simulation replicate ran"),
    ("int_c1_unit_statistic_1", "module_design",
     "cond.unit_statistic, 'zeta_r = sum_l w_l zeta_rl over its eligible source-label blocks l': per edge and scale "
     "the sum runs over the label blocks whose z and v exist, and the weights n_qc,l are normalised over these "
     "blocks, so a block that is ineligible on scale L, or has G' < 10 for an edge, drops out of that edge and scale "
     "only; the units of a donor-state are treated in the same way by cond.donor_state_value (cond/unit.py, "
     "unit_statistic, donor_state_value). Not taken: one set of weights per unit, fixed by scale O or by all its "
     "label blocks.",
     "can change the rows of units with several source labels: in the application and in the S5 plasmode, whose "
     "units keep their real label blocks (scale L); no number of the other simulations, whose units hold one block; "
     "written before any simulation replicate ran"),
    # cond/stage2.py, cond/multiplicity.py: stage 2 and the multiplicity families
    ("int_c1_stage2_1", "module_design",
     "cond.stage2, 'an edge without a testable contrast ... is outside the multiplicity families' and 'not testable "
     "when eta - q + 1 < 4', with cond.screen_multiplicity: an edge enters the point-null HTZ BH family when its "
     "omnibus is testable and it has at least one testable contrast (cond/stage2.py, ManyFits.point_null_p; "
     "cond/multiplicity.py, point_null). Not taken: every edge with a testable omnibus, whether or not a contrast is "
     "testable.",
     "can change the size of the point-null BH family and so its calls, in the application, in S4a and in the "
     "point-null FDR of S4b, which cond.fdr_claim_rule reads; written before any simulation replicate ran"),
    ("int_c1_stage2_2", "module_design",
     "cond.stage2, the floors 'nu < 4' of a contrast and 'eta - q + 1 < 4' of the omnibus: a test is testable when "
     "its df are at least 4 - 1e-9, because a fit with unit weights can have a df of exactly 4 (five donors with "
     "both states), which floating point returns just below or just above 4 (cond/stage2.py, DF_TOL). Not taken: the "
     "literal comparison.",
     "can change the testable count of the unit-weight fits (PB1) on designs whose exact df is 4, which would "
     "otherwise depend on rounding; the M2 rows cannot change, their weights being continuous; written before any "
     "simulation replicate ran"),
    ("int_c1_screen_multiplicity_1", "module_design",
     "cond.screen_multiplicity, 'sensitivities: BY in place of BH in stage 1': the BY sensitivity changes stage 1 "
     "only; stage 2 stays Holm at the level q R1/|E| with the R1 of BY (cond/multiplicity.py, screen). Not taken: "
     "the stage-2 level also divided by the harmonic sum of BY.",
     "can change the stage-2 calls of the BY sensitivity family of the application only; no switching rule reads "
     "them; written before any simulation replicate ran"),
    ("int_c1_s4b_null_1", "module_design",
     "sim.cond_s4b, 'FDR of meaningful edge-state calls (null: |delta_ek| <= m)': a true contrast is null when "
     "|delta| <= m + 1e-12, because the truths T2 and T3 put contrasts exactly on the boundary (a state at 0.3 among "
     "four gives the other three 0.1) and the floating-point value of such a contrast depends on the route of its "
     "computation (cond/multiplicity.py, interval_null, from which S4a and S4b take their flags). Not taken: the "
     "literal comparison in floating point.",
     "can change V_r and FDP_r of the meaningful calls in S4b T2 and T3, which clause (i) of cond.fdr_claim_rule "
     "reads; written before any simulation replicate ran"),
    ("int_c1_s4b_null_2", "module_design",
     "sim.cond_s4b, 'FDR ... of stage-1 selections (null: max_k |delta_ek| <= m)': the maximum runs over every "
     "eligible state of the edge, testable or not, in S4b (all edge-states of the incidence) and in S4a (the four "
     "states of every edge), so that a selected edge whose only contrast outside the margin is not testable counts "
     "as a true discovery of stage 1 (cond/multiplicity.py, edge_null; sim/cond/s4a.py; sim/cond/s4b.py). Not taken: "
     "the maximum over the testable contrasts only, the hypothesis that the Bonferroni p-value of "
     "cond.screen_multiplicity can detect.",
     "can change the reported FDR and power of stage-1 selections in S4b T2 and T3 (the reading taken gives the "
     "smaller count of false selections); cond.fdr_claim_rule does not read them; written before any simulation "
     "replicate ran"),
    # cond/naive.py: naive tests, size formula, decompositions
    ("int_c1_naive_methods_1", "module_design",
     "cond.naive_methods, 'z_k = atanh of the cell-level Spearman (midranks, clip 0.999) over all in-cap cells of "
     "state k's eligible blocks, pooled over donors and tissues': the pooled statistic is the scale-O statistic of "
     "cond.scales on the pooled cells, the midrank correlation of x = log1p(1e4 Y / lib) of the decontX counts with "
     "the library of the analysis (lib_nondom; lib_all in the lib_all analysis of the compositional arm), ranked "
     "over the cells of the pool (cond/naive.py, pool_statistics). Not taken: the Spearman correlation of the counts "
     "themselves, or of another normalised matrix.",
     "can change every M0, M0b and M1 rate: cells of different donors have different libraries, so the pooled ranks "
     "depend on the normalisation; written before any simulation replicate ran"),
    ("int_c1_naive_methods_2", "module_design",
     "cond.naive_methods, 'the grouped-jackknife variance of the pooled cells': the variant uses v_A + v_B, each the "
     "grouped jackknife of cond.unit_variance on the pooled cells of the pseudo-state with its floor 1/(n - 3), and "
     "each cell keeps the group of its own block allocation, cond.streams_and_resampling naming no stream for it "
     "(cond/naive.py, two_sample). Not taken: the jackknife without its floor, or a new permutation of the pooled "
     "cells on a new stream.",
     "can change the jackknife rows of cond_placebo_size.csv in the application, no simulated number (the variant is "
     "not simulated); written before any simulation replicate ran"),
    ("int_c1_size_formula_1", "module_design",
     "cond.size_formula, the shared-donor form of M0b ('A = state k and B = the unweighted mean of the other K_e - 1 "
     "states'), with sim.cond_run, 'cond.size_formula evaluated with the cell's scale-O tau_run, tau and tau_b': "
     "every term of V_true takes the squared weights of the contrast, so the run term of M0b in the run arm is "
     "tau_run^2 [W_run,k + (K_e - 1)^-2 sum_{l != k} W_run,l] (cond/naive.py, variances). Not taken: no run term for "
     "M0b, the key writing the weights for the 1/(n - 3) and donor terms only.",
     "can change the predicted M0b size of the 8 run-arm cells with tau_run > 0 in sim_cond_run.csv; written before "
     "any simulation replicate ran"),
    ("int_c1_size_formula_2", "module_design",
     "cond.size_formula, 'P_mean = the mean, over the placebo's tested edge-state x split units, of each unit's "
     "predicted size', with sim.cond_metrics, 'its band at f = 1 and f = 1.06': in a simulation cell the unit of the "
     "mean is the decided replicate (M0b) or the tested unit of a replicate (run split), each with its realised "
     "design, and the tau^2 are the realised scale-O values of the cell, so P_mean is the mean prediction at f = "
     "1.06 and the band runs from the mean at f = 1 to the mean at f = 1.06 (cond/naive.py, prediction_band; "
     "sim/cond/tables.py). Not taken: one prediction at the cell's average design, or a band from percentiles of "
     "tau.",
     "can change the predicted-size columns and the agreement labels of the M0b rows of S0, S1, S2 and the run arm "
     "(the size is not linear in the design); written before any simulation replicate ran"),
    ("int_c1_size_formula_3", "module_design",
     "cond.size_formula, 'with observed minus predicted and its interval reported': the difference is the observed "
     "size minus P_mean and its interval is the observed size interval minus P_mean, the prediction being treated as "
     "fixed; intervals that share an end point overlap (cond/naive.py, agreement). Not taken: the difference to the "
     "nearest end of the band, or an interval that includes the error of the prediction.",
     "can change the difference columns of cond_size_formula.csv and of the simulation tables, no agreement label; "
     "written before any simulation replicate ran"),
    ("int_c1_decompositions_1", "module_design",
     "cond.decompositions, 'the same split of M0's ... comparator per edge-state', with sim.cond_s2, 'of every M0 "
     "comparator pool': the comparator pool of state k is ranked on its own cells, its denominator is sd_a sd_b of "
     "these midranks and its states are the other K_e - 1 states, so that r_W + r_D + r_S equals the correlation "
     "whose z enters M0 (cond/naive.py, pool_statistics). Not taken: the midranks and the denominator of the pool of "
     "all states, with the sums restricted to the comparator.",
     "can change the r_S column of sim_cond_mixture.csv and the D-mix diagnostic of the application; written before "
     "any simulation replicate ran"),
    ("int_c1_lung_1", "module_design",
     "cond.lung, 'has the same sign and is significant in >= 3 of the 4 donors': per donor and state the contrast is "
     "the z of the donor's pooled cells of the state minus the mean z of the donor's other states with a statistic, "
     "with variance 1/(n_jk - 3) + (K_j - 1)^-2 sum_l 1/(n_jl - 3) and a two-sided normal test at 0.05; a state is "
     "replicated when at least 3 donors have a significant contrast of one sign, whatever the fourth donor shows "
     "(cond/naive.py, donor_replication). Not taken: the same sign in all 4 donors with significance in at least 3, "
     "3 significant donors of any sign, or a donor's z as the weighted mean of its label-block z.",
     "can change the replication rate of the lung-like arm of S5 in sim_cond_plasmode.csv and the count of "
     "cond_lung.csv; written before any simulation replicate ran"),
    # cond/comparators.py: comparators
    ("int_c1_alpha_1", "module_design",
     "shared.alpha with shared.p_value_empirical and shared.resampling_rules, which do not say whether a test calls "
     "at p <= alpha or at p < alpha: the resampling tests M1, CWB and M3, and PB1 and HKSJ, call when p <= 0.05, so "
     "that M1 calls at b <= 9 of 199 and a Besag-Clifford test with h = 20 calls exactly when fewer than 20 of its "
     "first 399 draws exceed; the analytic tests of M2, M0 and M0b call when p < 0.05, a call of the contrast t "
     "being exactly a 95% interval that excludes 0, and so does memento, as row memento_install writes it "
     "(cond/comparators.py; cond/naive.py; sim/cond/replicate.py). Not taken: p < alpha for the resampling tests.",
     "can change the rates of M1 (level 10/200 against 9/200) and of CWB and M3 above 16 donors (20/400 against "
     "19/400); a test with a continuous p-value is not affected; written before any simulation replicate ran"),
    ("int_c1_methods_cwb", "module_design",
     "sim.cond_methods, 'the CR2 Wald omnibus against a null-imposed cluster wild bootstrap (common mean, the fit's "
     "weights and CR2 adjustment matrices reused ...)': the null model is the common weighted mean of the scale-O "
     "fit of M2; its residuals are multiplied by one weight per donor without a prior CR2 adjustment; the statistic "
     "of a draw is the CR2 Wald statistic of equal state means with the weights and adjustment matrices of the fit, "
     "tau^2 not being estimated again; the test runs whenever the scale-O fit exists, without the df floor of the "
     "HTZ omnibus (cond/comparators.py, cwb; sim/cond/replicate.py). Not taken: null residuals first multiplied by "
     "the CR2 adjustment matrices of the null model, weights estimated again in each draw, or the floor eta - q + 1 "
     ">= 4.",
     "can change the CWB rows, in particular at small J; no rule reads them; written before any simulation replicate "
     "ran"),
    ("int_c1_methods_hksj", "module_design",
     "sim.cond_methods, 'REML random-effects meta-analysis of the paired differences, Hartung-Knapp-Sidik-Jonkman "
     "interval with t_{J'-1}': the variance of a paired difference zeta_j1 - zeta_j2 is v_j1 + v_j2, and the "
     "variance factor of the interval is not truncated at 1 (cond/comparators.py, hksj). Not taken: the ad hoc "
     "variant, which never lets the variance fall below the ordinary random-effects variance.",
     "can change the HKSJ rows of S0; no rule reads them; written before any simulation replicate ran"),
    ("int_c1_methods_pb1", "module_design",
     "sim.cond_methods, 'PB1 = unweighted donor-state z, OLS on one-hot states, CR2, Satterthwaite t': PB1 tests "
     "state 1 against the unweighted mean of the other states, the contrast of the M2 contrast t, and takes the "
     "floor of 4 degrees of freedom in every cell, the 30 rule cells with J = 4 of sim.cond_j_min_size included, "
     "where the M2-O contrast t is read without it; its decision below the floor is kept and the tables print its "
     "rate at any df (cond/comparators.py, pb1; sim/cond/replicate.py). Not taken: PB1 as the test of state 1 "
     "against state 2, or no floor for PB1 where M2-O has none.",
     "can change the PB1 rows of S0 (which contrast; the decided counts at J = 4 and 5): at J = 4 every PB1 row is "
     "untestable, the df of unit weights being at most 3.92, so the weighted and the unweighted CR2 t are compared "
     "there on the rates at any df; written before any simulation replicate ran"),
    ("int_c1_methods_m1", "module_design",
     "sim.cond_methods, 'M1 = cell-level state-label permutation of z_1 - z_2 over the pooled cells of states 1 and "
     "2, B = 199': the test is two-sided (b counts the draws with |z*_1 - z*_2| >= |z_1 - z_2|); a draw permutes the "
     "state labels over the pooled cells with the group sizes kept and the donors ignored, and the midranks are "
     "computed again within each permuted group (cond/comparators.py, m1). Not taken: a one-sided test, or midranks "
     "fixed from the pooled sample of both states.",
     "can change the M1 rows of S0 (by about a factor of two in the tail for the sides, slightly for the ranks); "
     "written before any simulation replicate ran"),
    ("int_c1_memento_1", "module_design",
     "cond.memento, 'used as a two-group comparison of the pair's correlation between two (pseudo-)states', with row "
     "memento_install: the settings that neither names are those of the package's two-group wrapper: groups donor x "
     "state, one indicator per donor as covariate, min_perc_group 0.9 as that wrapper sets it (the default of the "
     "signature is 0.7), the defaults of the set-up call, one process and the normal approximation; the third count "
     "column is the rest of the cell's library (lib_nondom less the two counts; in S5 the real raw library less the "
     "two simulated counts), and in S5 the two states are the first two eligible states of the profile "
     "(cond/comparators.py, memento_test; sim/cond/replicate.py; sim/cond/s5.py). Not taken: min_perc_group 0.7.",
     "can change the share of replicates in which memento's filter drops a gene (counted as untestable) and so the "
     "memento rows of low-detection cells; the size factor is the subject of row dev_memento_size_factors; memento "
     "rows enter no switching rule; written before any simulation replicate ran"),
    ("int_c1_memento_2", "module_design",
     "cond.memento, 'its random numbers are seeded from <data stream>.memento in simulation': the seed is the "
     "integer that common.seed_for gives for that label, modulo 2^32, passed as the random_state of the package's "
     "test; the test takes a seed, so the global numpy generator is not seeded (cond/comparators.py, memento_test). "
     "Not taken: an integer drawn from the generator of the label.",
     "can change the bootstrap draws of every memento row, not their law; written before any simulation replicate "
     "ran"),
    ("int_c1_run_rules_1", "module_design",
     "sim.run_rules (ii), 'the status 'decided', 'untestable' or the failure reason': a comparator row is "
     "'untestable' when the design lacks what the test needs (no donor with both states for M3 and memento, fewer "
     "than two for HKSJ, a state without rows for PB1 or with fewer than two cells for M1, one state for CWB, a gene "
     "that memento's filter drops), and any other status is a failure reason (a value that is not finite, a failed "
     "stage-2 fit, a statistic that does not exist, an error inside memento); an untestable replicate is written as "
     "a row, and an exception in an analysis stops the run and is never turned into a failure row "
     "(cond/comparators.py; sim/store.py). Not taken: every non-decision a failure, or a closed list of failure "
     "codes.",
     "can change the columns n_untestable and n_failed of the comparator rows and, through the rows present, the "
     "decided fraction that sim.switch_rules (ii) compares with 0.5; no rate over decided replicates; written before "
     "any simulation replicate ran"),
    # sim/summary.py, sim/store.py: intervals, labels, counts
    ("int_c1_mc_interval_1", "module_design",
     "shared.mc_interval, 'the replicate-bootstrap percentile interval (2,000 resamples of the replicates or draws, "
     "stream <cell or placebo label>.mcboot)', silent on the order of the draws and on the quantile rule: one "
     "generator of the label; resample b = 0, ..., 1,999, in this order, draws n indices with replacement in one "
     "call; the values are passed in increasing replicate order; the limits are the 0.025 and 0.975 quantiles by "
     "linear interpolation between order statistics; rows of one cell on one label with the same n share their "
     "resampled indices (sim/summary.py, bootstrap_interval). Not taken: another draw order or quantile rule.",
     "can change every reported bootstrap limit, and those that cond.fdr_claim_rule reads, at Monte Carlo level; "
     "written before any simulation replicate ran"),
    ("int_c1_mc_interval_2", "module_design",
     "shared.mc_interval, '2,000 resamples of the replicates or draws', silent on a resample whose statistic does "
     "not exist (a pooled rate whose resample holds no decided test, a ratio with a zero denominator): the limits "
     "are then missing and no resample is dropped (sim/summary.py, bootstrap_interval). Not taken: the quantiles of "
     "the resamples that exist.",
     "can change a bootstrap interval, to missing, only in a cell where some resample holds no decided test (few "
     "replicates with a test); written before any simulation replicate ran"),
    ("int_c1_mc_interval_3", "module_design",
     "shared.mc_interval, 'the design effect N / n_eff and the replicate-bootstrap percentile interval ... are "
     "reported next to it', for a pooled rate: the bootstrap resamples every replicate read, those without a decided "
     "test (m_r = 0) included, as rows (x_r, m_r) with the ratio of the sums; where the cluster of the rate is the "
     "profile (S5) it resamples profiles (sim/summary.py; sim/cond/tables.py; sim/cond/s5.py). Not taken: only the "
     "replicates with m_r >= 1 resampled.",
     "can change the bootstrap interval printed next to a pooled rate (run-split placebo, S4a, S4b, S5), a companion "
     "interval that sets no label and enters no rule; written before any simulation replicate ran"),
    ("int_c1_mc_interval_4", "module_design",
     "shared.mc_interval, the probability of the label calibrated 'at the cell's n' that every simulation table "
     "prints next to a Bradley label, silent for a pooled rate, whose n is an effective size: the probability is "
     "computed at the Korn-Graubard effective size rounded half up to an integer (sim/summary.py, p_calibrated). Not "
     "taken: N, the number of pooled tests.",
     "can change one descriptive column of the rows with a pooled rate; written before any simulation replicate ran"),
    ("int_c1_mc_interval_5", "module_design",
     "shared.mc_interval, 'outside a switching rule, in which the method returned a decision; in a switching rule n "
     "= n_decided ...', with sim.cond_metrics, 'the reported limits of the summary tables are computed by the tables "
     "command from the same counts and enter no rule': every row of the summary tables of the cell-level scenarios, "
     "of S4a and of S6 leaves a failed replicate out of x and n and reports it in n_failed, also the 216 rows of the "
     "tests that entries 1 and 2 of sim.switch_register read (the M2-O contrast t of the 150 rule and check cells, "
     "the M2-L contrast t of the 66 named and veto cells); for these a failure counts as an event only in the count "
     "rows of sim_cond_switch_inputs.csv, from which the rule computes x = n_events + n_failed (sim/cond/tables.py; "
     "sim/cond/s4a.py; sim/cond/s6.py); the rows of S4b and S5 that entry 3 reads are the subject of row "
     "int_c1_fdr_claim_rule_2. Not taken: a failure counted as an event in the summary rows of the cells that "
     "entries 1 and 2 read.",
     "can change, only if a fit fails, the rate, limits and label of those summary rows (among them the row of the "
     "macros nCondSzeroMtwoO*), which then differ from the rate that the rule judges; written before any simulation "
     "replicate ran"),
    ("int_c1_replicate_policy_1", "module_design",
     "sim.replicate_policy, the label 'not resolved at R = <R>' in classes P and X and 'in any row with fewer than "
     "1,000 decided replicates', with sim.cond_metrics, '<R> = n, the row's count of decided replicates': the n of "
     "the threshold and of <R> is the n of the row's interval, the replicates with a decision (outside a switching "
     "rule a failure is not in it), and for a pooled rate the decided replicates summed over what it pools "
     "(sim/summary.py, class_wording). Not taken: the design R of the row, or the n_decided of sim.switch_register, "
     "which includes failures.",
     "can change the wording of a label, not a number: a row with untestable or failed replicates prints that "
     "smaller n (R = 500 with 13 untestable prints R = 487), and a class C or D row with 1,000 replicates and one "
     "failure reads 'not resolved at R = 999'; written before any simulation replicate ran"),
    ("int_c1_metrics_paired", "module_design",
     "sim.cond_metrics, 'a paired difference of two rejection rates on the same replicates (S2, S6) has the "
     "replicate-clustered interval mean +- 1.96 SD / sqrt(R)': the difference uses the replicates in which both "
     "tests are decided; a replicate in which either is untestable or failed is left out and counted (n_dropped); R "
     "is the number of complete pairs and the SD has R - 1 (sim/summary.py, paired_difference; sim/cond/s6.py). Not "
     "taken: a missing decision counted as a non-rejection and every replicate used.",
     "can change the paired differences of S2 and S6 and their three-way labels, among them the cluster-minus-oracle "
     "difference that two licensed sentences read: in S6 the cluster-state test can be untestable where the oracle "
     "test is decided; written before any simulation replicate ran"),
    # sim/cond/design.py: cells, rows and classes of the design
    ("int_c1_generator_cell_ids", "module_design",
     "sim.cond_generator, 'otherwise the cell's factor values written <factor>=<value> in the factor order of the "
     "design key': a cell id holds the factors that vary between the cells of its key, in the order in which the key "
     "lists them, and not its constants; for the run arm, whose id no key prints, this gives ids of the form "
     "J=8,nbar=200,tau_run=0.02 (sim/cond/design.py). Not taken: the constants written as well (tau=0.05 and "
     "rho0=0.3 added to the run-arm id).",
     "can change the stream labels and so the seeds of the 12 run-arm cells (same law, numbers within Monte Carlo "
     "error; no macro reads a run-arm cell id); written before any simulation replicate ran"),
    ("int_c1_s1_1", "module_design",
     "sim.cond_s1, 'R = 3,000 on scales L and L2 in the 9 cells of factors (i)-(iii) and the 3 baseline cells, and R "
     "= 1,000 on scales O and D in these cells': these 12 cells hold 3,000 datasets, and scales O and D, with M0b "
     "and the CWB comparator, read the first 1,000 (sim/cond/design.py). Not taken: another subset of 1,000 "
     "replicates.",
     "can change which replicates the scale-O and scale-D rows of S1 read, among them the rows of the macros "
     "nCondSoneDet* and nCondSoneDepth* (same law, no claim); written before any simulation replicate ran"),
    ("int_c1_methods_first_1000", "module_design",
     "sim.cond_methods, 'first 1,000 replicates' of M1 and of the CWB comparator, and M1 'on the S0 cells with nbar "
     "= 200, J in {8, 16}, rho0 = 0.3, the median pair and every tau': in a cell with R = 500 the row reads all 500 "
     "replicates and is class P (CWB in the 60 S0 cells with R = 500 and in the alt and lung-like arms of S5, M1 in "
     "the two cells with tau = 0.20), and 'every tau' includes tau = 0.20, so M1 runs in 8 cells "
     "(sim/cond/design.py). Not taken: no such row in a cell with fewer than 1,000 replicates, or M1 at tau <= 0.10 "
     "only, as for memento.",
     "can change which comparator rows the tables hold (62 CWB rows and 2 M1 rows), no number of another row and no "
     "claim; written before any simulation replicate ran"),
    ("int_c1_methods_cells_1", "module_design",
     "sim.cond_methods, which gives PB1, HKSJ and M3 no cell set, with sim.cond_s0, 'and the CWB, PB1, HKSJ, M1, M3 "
     "and memento rows of sim.cond_methods': PB1, HKSJ and M3 run in S0 only, on scale O, in every replicate of "
     "every S0 cell (sim/cond/design.py). Not taken: these comparators in every cell-level scenario.",
     "can change which comparator rows exist, and the cost; no number of another row (each method has its own "
     "sub-stream) and no claim (no comparator row enters a rule or a licensed sentence); written before any "
     "simulation replicate ran"),
    ("int_c1_methods_cells_2", "module_design",
     "sim.cond_methods, 'M0 and M0b (cond.naive_methods; ...)', without a cell set: a naive method runs where a key "
     "names it: M0b in S0, S1, S2 and the run arm (cond.size_formula), in S2b, in the null and alt arms of S5 and in "
     "the compositional arm; M0 in S0, in S2 and in the null and alt arms of S5; neither in S3, S4a, S6, the "
     "misspecification arms or the lung-like arm of S5 (sim/cond/design.py). Not taken: M0 and M0b in every "
     "cell-level cell.",
     "can change which naive rows the tables hold, no number of another row and no claim; written before any "
     "simulation replicate ran"),
    ("int_c1_s5_arm_rows", "module_design",
     "sim.cond_s5, 'lung-like arm (arm=lung): ... giving the replication rate at a constant latent correlation of "
     "the cond.lung replication count', with sim.cond_methods: the lung-like arm holds three rows on scale O, M2-O "
     "(the estimates that cond.lung reports), the replication count and the CWB comparator, and no M2-L, M0 or M0b "
     "row; the null and alt arms hold M2-O, M2-L, M0, M0b and CWB, and memento runs in the null arm only "
     "(sim/cond/design.py). Not taken: the lung-like arm analysed as the immune arms.",
     "can change which rows sim_cond_plasmode.csv holds for a class-P arm, no claim (the licensed quantity of the "
     "lung-like arm is the replication rate); written before any simulation replicate ran"),
    ("int_c1_s4a_scale", "module_design",
     "sim.cond_s4a, 'all 200 edges analysed at once with the application code (shared ranks)', which names no scale: "
     "one analysis, M2-O on scale O, the scale of the truths and metrics of the key and of the FDR statements "
     "(sim/cond/design.py; sim/cond/s4a.py). Not taken: scales O and L, or all four.",
     "can change which rows sim_cond_power.csv holds for S4a (no scale-D or scale-L rows, which would have no "
     "truth), no claim; written before any simulation replicate ran"),
    ("int_c1_replicate_policy_2", "module_design",
     "sim.replicate_policy, class C at 'R >= 1,000', against sim.cond_s0, 'the J = 6 cells are class C', "
     "sim.cond_s1, 'every other S1 row is class C', and sim.cond_s3, 'the boundary arm is class C': a row is class C "
     "only at 1,000 replicates or more, so the six J = 6 cells of S0 at tau = 0.20 (R = 500) and the memento rows of "
     "S1 (500 replicates) are class P, and both rows of a boundary cell of S3 (M2-O and M2-L, R = 1,000) are class C "
     "(sim/cond/design.py). Not taken: class C for all 24 cells with J = 6 and for the memento rows of S1, or class "
     "P for the scale-L row of a boundary cell.",
     "can change the wording of the labels of these rows (6 cells of S0, 15 memento rows, 4 scale-L rows), no number "
     "and no claim; written before any simulation replicate ran"),
    # data/design_sets.py, sim/cond/inputs.py: edge sets and design values
    ("int_c1_edge_sets_1", "module_design",
     "shared.edge_sets, silent on the order of the pairs of a set, with sim.cond_s5, '200 profile edges drawn "
     "uniformly without replacement from E1 at J*', and sim.cond_s4b: the pairs of a membership list are sorted by "
     "the Ensembl id of the TF and then of the target; the 200 profiles are one draw of 200 indices without "
     "replacement on that order, profile r being the r-th pair drawn, and the S4b incidence numbers its edges, TFs "
     "and targets in the same order (data/design_sets.py; sim/cond/inputs.py). Not taken: the gene column order of "
     "the extract, symbol order, or a sorted draw.",
     "can change which 200 pairs are the S5 profiles, which pair has which profile id and which edges the truth "
     "stream of S4b picks (same law, no claim); written before any simulation replicate ran"),
    ("int_c1_generator_targets", "module_design",
     "sim.cond_generator, 'the medians over the immune E1 edge-states at J_min = 5': the eligible edge-states of the "
     "pairs that are in E1 at J_min = 5, 76,790 edge-states (sim/cond/inputs.py). Not taken: every edge-state with "
     "at least 5 donors, also of pairs with one eligible state (80,336), under which d_target is 0.35 in place of "
     "0.36 and the high pair (0.62, 0.58) in place of (0.62, 0.59).",
     "can change the marginals of every cell-level simulation cell (the detection and reliability targets and the "
     "three detection pairs); written before any simulation replicate ran"),
    ("int_c1_generator_depth_sd", "module_design",
     "sim.cond_generator, 'the pooled within-block SD of log lib_decontx_nondom' and 'the SD across donors of the "
     "donor-mean log lib_decontx_nondom': per state over its eligible label blocks, the pooled SD is the root of the "
     "summed within-block sums of squares over N - B; a donor's mean weights its blocks by their cells, the SD "
     "across donors divides by donors - 1 and is not corrected for the sampling error of the donor means; the same "
     "per-state pooled SD gives the extremes of factor (iii) of sim.cond_s1 (sim/cond/inputs.py). Not taken: a "
     "donor's mean as the unweighted mean of its block means (sd_eta 0.28719 in place of 0.28709).",
     "can change the depth spread of every simulated unit, in the fourth decimal; written before any simulation "
     "replicate ran"),
    ("int_c1_compositional_1", "module_design",
     "sim.cond_compositional, 'f_i ~ Beta fitted by quantile matching (q25, q75)': the Beta law whose 0.25 and 0.75 "
     "quantiles equal the two quantiles of design_libraries.csv at the precision stored there, which gives "
     "Beta(3.280, 2.483) for the plasma-cell law and Beta(17.015, 29.053) for the B-cell law (sim/cond/inputs.py). "
     "Not taken: the three-decimal values that the key prints, which give Beta(3.268, 2.476) and Beta(17.026, "
     "29.111).",
     "can change, slightly, the dominant share and so the lib_all analysis of the 2 cells of the arm; no claim; "
     "written before any simulation replicate ran"),
    ("int_c1_compositional_2", "module_design",
     "sim.cond_compositional, 'each cell carries one dominant pseudo-gene count D_i' and 'lib_all = lib_nondom / (1 "
     "- f)': f_i is drawn per cell from the Beta law of its state and lib_all is the real number lib_nondom / (1 - "
     "f_i); no count D_i is drawn (sim/cond/generator.py). Not taken: a drawn dominant count, with lib_all its sum "
     "with lib_nondom.",
     "can change the lib_all analysis of the 2 cells of the arm; written before any simulation replicate ran"),
    # streams and the order of the draws
    ("int_c1_streams_1", "module_design",
     "sim.cond_taucal, 'on the common-random-number stream sim.cond.taucal.<cell id>', and sim.cond_truth, 'one "
     "stream sim.cond.truth.<scenario>.<cell id without the effect size> per cell', which do not spell out these "
     "ids: a tau target has the id tau=<tau>,rho0=<rho0>,pair=<median, low or s6> and a tau_run target "
     "tau_run=<tau_run>,rho0=0.3,pair=median; the effect size left out of a truth stream is delta_1 of S3, so the S3 "
     "cells of one arm, J, nbar and tau share their truth draws; the attenuation ceiling is computed on "
     "sim.cond.truth.s3.ceiling and the S4a truths on sim.cond.truth.s4a.B with its sub-streams library and sibling "
     "(sim/cond/calibrate.py; sim/cond/truth.py; sim/cond/s4a.py). Not taken: any other form of these ids.",
     "can change the seeds of the calibration and truth runs, so each solved tau_lat, latent effect and true "
     "contrast within its tolerance or Monte Carlo error; written before any simulation replicate ran"),
    ("int_c1_streams_2", "module_design",
     "sim.streams, 'a design-level draw shared by the cells of one scenario comes from' a label "
     "sim.<component>.<scenario>.<purpose>, and '<cell label>.mcboot[.<table or quantity>]', for the labels that no "
     "C1 key names: the lung-like profiles of S5 are drawn on sim.cond.s5lung.profiles; the jackknife allocations of "
     "the cluster units of S6 on <data stream>.jk.cluster; the bootstrap intervals of a cell on <cell label>.mcboot "
     "followed by a token of the quantity (for example dvar for the D-var ratios of S0, run_split for the run-split "
     "placebo, fdr.<family> in S4a, <family> in S4b, misclassification in S6) (sim/cond/inputs.py; sim/cond/s6.py; "
     "sim/cond/tables.py; sim/cond/s4a.py; sim/cond/s4b.py). Not taken: one stream for the immune and the lung-like "
     "profile draws, the cluster units on <data stream>.jk, or one mcboot label for every quantity of a cell.",
     "can change which lung pairs are profiles (a class-P arm), the jackknife groups of the S6 cluster units and the "
     "resamples of these bootstrap intervals (same laws); written before any simulation replicate ran"),
    ("int_c1_streams_3", "module_design",
     "sim.cond_generator, 'the data of replicate r of cell c come from sim.cond.<scenario>.<cell id>.rep<rrrr>', "
     "silent on the order of the draws within the stream: one generator per dataset, with a fixed order that the "
     "docstring of each generator module states (in the cell-level scenarios: the donors of each state, the effects "
     "of every pool donor and donor-state with the unit sizes, the draws of the scenario, the cells of all units at "
     "once in the order of donor and state, then the redraws round by round); S4a, S4b and S5 fix theirs in the same "
     "way, and the shifted state of the alt arm of S5 is one integer per replicate on <data stream>.alt "
     "(sim/cond/generator.py; sim/cond/s4a.py; sim/cond/s4b.py; sim/cond/s5.py). Not taken: a stream or a block of "
     "draws per unit.",
     "can change every simulated count (same law, no claim); written before any simulation replicate ran"),
    ("int_c1_streams_4", "module_design",
     "sim.cond_generator, 'the randomness of each method comes from the sub-stream <data stream>.<token>': one "
     "generator per token and replicate; the jackknife allocations are drawn on jk for the units in the order of "
     "donor and then state, one permutation each, and both analyses of the compositional arm use the same "
     "allocations; M1 and memento receive the cells of states 1 and 2 with the units in that order and the cells in "
     "block order (sim/cond/replicate.py). Not taken: a label per unit under the token, or the cells ordered by "
     "state and then donor.",
     "can change the jackknife variances of every unit and the p-values of M1 and memento (same law, numbers within "
     "Monte Carlo error); written before any simulation replicate ran"),
    # sim/cond/generator.py: replicate datasets of the cell-level scenarios
    ("int_c1_generator_redraw", "module_design",
     "sim.cond_generator, 'a unit that fails is redrawn from the continuing data stream (at most 1,000 times ...)': "
     "a unit that fails the detection rule keeps its donor, state, size and effects (alpha, eta, b, u, and its run "
     "split, run effects and sub-state share where the scenario has them); only its cells are drawn again, all "
     "failing units of a round together in unit order; in S5 the same holds for a simulated label block of the real "
     "design, which is absent when it never passes (sim/cond/generator.py; sim/cond/s5.py). Not taken: the size and "
     "the effects drawn again too.",
     "can change the law of the units at low detection and small n, where redraws are frequent, and the design of "
     "every S5 replicate; written before any simulation replicate ran"),
    ("int_c1_generator_detection", "module_design",
     "sim.cond_generator, 'every simulated unit must pass shared.block_gene_detection for both genes on its cells': "
     "the rule is applied to the two genes of the pair on all cells of the unit: in the run arm on the two runs "
     "together, in S6 on a and b only, also on the single block of a D-var replicate, and in S4a on every one of the "
     "120 genes (sim/cond/generator.py; sim/cond/s4a.py). Not taken: no rule in D-var, a rule per run, or in S4a no "
     "redraw and an eligibility per edge as in the application.",
     "can change the D-var cells at low detection, whose blocks are conditioned on passing (at detections (0.05, "
     "0.05) and n = 50 a block needs many redraws, and the blocks that pass have a higher realised detection than "
     "the stated one), hence the kappa_l that S4b takes from them, and in principle the S4a datasets; written before "
     "any simulation replicate ran"),
    ("int_c1_generator_sigma", "module_design",
     "sim.cond_generator, 'a scenario that sets another detection solves m_gk for it and keeps the calibrated "
     "sigma_g': the low and the high detection pair keep the sigma_g solved at the median pair, and the reliability "
     "that each pair then implies is written to sim_cond_calibration.csv (sim/cond/calibrate.py). Not taken: sigma_g "
     "solved again at each pair.",
     "can change the reliability, the L-eligibility and the attenuation of every low-pair and high-pair cell; "
     "written before any simulation replicate ran"),
    ("int_c1_generator_library", "module_design",
     "sim.cond_s6, 'x = log1p CP10k over the 200 genes', and sim.cond_s4a, which names no library: in the scenarios "
     "with more than two genes the library of a cell is the sum of the counts of all its genes plus the rest count Z "
     "~ Poisson(s_i) of sim.cond_generator (200 genes in S6, 120 in S4a), and every gene has its own donor effect "
     "alpha_jg (sim/cond/generator.py; sim/cond/s4a.py). Not taken: a library of the scenario's genes only, without "
     "Z.",
     "can change the scale-O ranks of S4a and the clustering of S6, on which two licensed sentences rest; written "
     "before any simulation replicate ran"),
    ("int_c1_s1_2", "module_design",
     "sim.cond_s1, factors (ii) and (iii), 'S of state 1 = the largest and S of states 2-4 = the smallest' and the "
     "same for sd_lib: m_g and sigma_g stay at their calibrated values, so the detection and the reliability of each "
     "state follow its depth or its library spread, and the implied values are written to sim_cond_calibration.csv "
     "(sim/cond/generator.py; sim/cond/calibrate.py). Not taken: m_g solved again per state to keep the detection.",
     "can change the marginals of the 6 cells of factors (ii) and (iii), which are named cells of "
     "cond.l_scale_switch on scale L; written before any simulation replicate ran"),
    ("int_c1_s2_1", "module_design",
     "sim.cond_s2, 'per replicate the exact E5a components ... of every M0 comparator pool' and 'the within-state "
     "methods report the state-1 and state-2 contrasts': in S2, M0, M0b and M2 give a row for state 1 and for state "
     "2, and the E5a components are stored for the comparator pools of these two M0 tests only; in every other "
     "cell-level scenario only state 1 is tested (sim/cond/replicate.py, TESTED_STATES). Not taken: M0 and the E5a "
     "components of its comparator pool for all four states.",
     "can change which rows sim_cond_mixture.csv holds (none for states 3 and 4, which are exchangeable with state "
     "2), no number of another row; written before any simulation replicate ran"),
    ("int_c1_s2b_1", "module_design",
     "sim.cond_s2b, 'state 1 is a mixture of two sub-states whose log-means of a and b differ by Delta_sub ... (both "
     "genes up in sub-state 2)': sub-state 1 has the calibrated log-means of states 2-4 and sub-state 2 has both "
     "raised by Delta_sub; each cell of a state-1 unit is in sub-state 2 with probability pi_j, independently, pi_j "
     "being drawn per pool donor (sim/cond/generator.py). Not taken: the two sub-states placed symmetrically about "
     "the calibrated log-mean, or exactly round(pi_j n) cells in sub-state 2.",
     "can change the marginals of state 1, so the true annotated-state delta and the reported artefact rate of the "
     "12 S2b cells; written before any simulation replicate ran"),
    ("int_c1_s2b_2", "module_design",
     "sim.cond_s2b, 'and the inflation of tau^2-hat': the mean tau^2-hat of the M2-O fit over the replicates divided "
     "by the square of the cell's realised scale-O tau of the unmixed states 2-4 (column tau2_inflation of "
     "sim_cond_mixture.csv; sim/cond/tables.py). Not taken: the ratio to the mean tau^2-hat of the cell with s_pi = "
     "0.",
     "can change one descriptive column of the 12 S2b cells; written before any simulation replicate ran"),
    ("int_c1_s3_1", "module_design",
     "sim.cond_s3, 'the latent Delta of the full-donor targets {0.15, 0.20, 0.30} applied to a random half of state "
     "1's donors (stream <data stream>.half ...)': a half-donor cell takes the Delta solved for the full-donor cell "
     "with the same target, J, nbar and tau, and its detection pair, and is unreachable when that cell is; the half "
     "is the first J/2 of a random permutation of state 1's donors on that sub-stream (sim/cond/generator.py; "
     "sim/cond/truth.py). Not taken: a Delta solved on the half cell's own truth stream.",
     "can change the latent effect of the 6 half-donor cells (class P); written before any simulation replicate ran"),
    ("int_c1_run_1", "module_design",
     "sim.cond_run, 'the simulated run-split placebo (run 1 against run 2 in each unit, cell-level 1/(n - 3) test)': "
     "every unit of the dataset, of all four states, gives one test, the z of run 1 minus the z of run 2 with "
     "variance 1/(n_1 - 3) + 1/(n_2 - 3), and is tested when both runs hold at least 50 cells and both genes pass "
     "shared.block_gene_detection in each run (the rules of cond.placebo_run_split); the size is the pooled rate sum "
     "x_r / sum m_r over the replicates with the Korn-Graubard interval of shared.mc_interval, the replicate as the "
     "cluster, next to the mean over the tested units of the size that cond.size_formula predicts (cond/naive.py, "
     "run_split; sim/cond/tables.py). Not taken: one test per replicate, the units of state 1 only, the mean of the "
     "per-replicate rates, or every unit whose runs hold more than 3 cells.",
     "can change the run-split placebo row of sim_cond_run.csv (rate, interval, label) and its prediction; the "
     "larger run's share is drawn from real shares of up to 0.998, so a unit can have a run below 50 cells (at nbar "
     "= 200 about a third of the units) and is then counted as untestable; written before any simulation replicate "
     "ran"),
    ("int_c1_run_2", "module_design",
     "sim.cond_run, 'run mean shifts of both genes' log-rates ~ N(0, 0.1^2)': one independent shift per run and "
     "gene, as alpha_jg is per donor and gene (sim/cond/generator.py). Not taken: one shift per run, common to both "
     "genes, which would add between runs a covariation of the two gene means of one sign that cond.size_formula "
     "omits.",
     "can change the sizes of M0b and of the run-split placebo in the 12 run-arm cells against their "
     "cond.size_formula predictions; written before any simulation replicate ran"),
    ("int_c1_run_3", "module_design",
     "sim.cond_run, 'each unit's cells are split into 2 10X runs', for the size of M2-O: the unit of M2-O is one "
     "label block that holds both runs, with z over all its cells and one jackknife allocation over the block, as a "
     "label block with two runs is one block in the application (sim/cond/replicate.py). Not taken: a z per run, "
     "combined by cell shares.",
     "can change the M2-O rows of sim_cond_run.csv; written before any simulation replicate ran"),
    ("int_c1_dvar_1", "module_design",
     "sim.cond_dvar, 'one block per replicate ... library as in sim.cond_generator ... m solved for each detection': "
     "the block has no donor effect (alpha = 0, eta = 0) and no latent heterogeneity, its correlation being the "
     "stated rho, and m is solved so that the block itself has the stated detection, also for the pairs named low "
     "and median (sim/cond/generator.py; sim/cond/calibrate.py). Not taken: alpha and eta drawn per replicate, which "
     "would add a between-donor part to the Monte Carlo variance of zeta-hat wherever rho is not 0.",
     "can change the D-var ratios at rho = 0.3 and 0.6 and, through kappa_l, the working variances of S4b; a D-var "
     "block named median has the detection of one block, not the donor average of S0; written before any simulation "
     "replicate ran"),
    # sim/cond/calibrate.py: calibration of the heterogeneity
    ("int_c1_taucal_1", "module_design",
     "sim.cond_taucal, 'solved by bisection on [0, 1.5], tolerance 0.005 on tau': the realised tau is evaluated at 0 "
     "and at 1.5 first; a target at or below the first value runs at 0 and one at or above the second at 1.5; "
     "otherwise the first trial value whose realised tau is within 0.005 of the target is taken "
     "(sim/cond/calibrate.py). Not taken: the bisection continued until the bracket of tau_lat is short.",
     "can change the realised tau of a cell within 0.005 of its target; the realised value is reported and is the "
     "one that the tables and the size formula use; written before any simulation replicate ran"),
    ("int_c1_taucal_2", "module_design",
     "sim.cond_taucal, 'the covariance over the same 500 donors of the scale-O z of two units of one donor in two "
     "different states': a third unit per donor with its own u, drawn after the first two units of every donor on "
     "the same stream; tau_b^2 is the covariance of the first and the third unit, floored at 0 and capped at the "
     "realised tau^2, and tau_u^2 = tau^2 - tau_b^2 (sim/cond/calibrate.py). Not taken: the covariance without floor "
     "and cap.",
     "can change tau_b and tau_u and so the M0b sizes that cond.size_formula predicts; written before any simulation "
     "replicate ran"),
    ("int_c1_taucal_3", "module_design",
     "sim.cond_taucal, 'tau_run of the run arm is defined and solved in the same way': the calibration units carry "
     "the run mean shifts of sim.cond_run, one per run and gene, so tau_run is the SD between the runs of a unit as "
     "the arm generates them; tau_run = 0 means tau_run,lat = 0, with its realised value reported; the bisection and "
     "its tolerance of 0.005 are those of tau, so a target of 0.02 is met within 0.015 to 0.025 "
     "(sim/cond/calibrate.py). Not taken: a calibration with the latent h alone, or a tighter tolerance for tau_run.",
     "can change tau_run,lat by less than its tolerance; the realised tau_run (0.019 and 0.047 for the targets 0.02 "
     "and 0.05 on the design values) is what cond.size_formula reads; written before any simulation replicate ran"),
    ("int_c1_taucal_4", "module_design",
     "sim.cond_taucal, 'tau = 0.05 x rho0 in {0, 0.3} at the S6 base detection (S6)': the calibration units of these "
     "two targets are units of the pair at detection (0.3, 0.3) whose library holds no other gene "
     "(sim/cond/calibrate.py). Not taken: units with the 198 other genes of S6 in the library (about 3% more depth).",
     "can change the tau_lat of the S6 cells by far less than the tolerance of the calibration; written before any "
     "simulation replicate ran"),
    ("int_c1_taucal_5", "module_design",
     "sim.cond_taucal, 'a cell whose (tau, rho0, detection) is not a target uses the target with the same tau and "
     "rho0 at the median pair', silent on the realised tau of such a cell: every law of a step-1 cell that is not a "
     "target (48 laws: S3 at the high pair, the two misspecification arms, the states of the S1 factors, state 1 of "
     "S2, of S2b and of S6 with Delta_ab = 1.0, the lib_all analysis of the compositional arm) is evaluated once at "
     "the tau_lat of its target, on its own stream sim.cond.taucal.<law id>, and its realised scale-O tau, tau_b and "
     "tau_u are stored with a flag that tau was not calibrated for it; the data do not change "
     "(sim/cond/calibrate.py, laws, law_rows). Not taken: the realised tau of the target printed for these cells.",
     "can change the columns tau and tau_b of the tables and the cond.size_formula predictions built on them, no "
     "simulated number: on the design values an S3 cell at the high pair has a realised tau of 0.083 at tau = 0.05 "
     "and of 0.175 at tau = 0.10, the zero-inflated arm about 0.04 and the gamma arm about 0.07; the part of tau^2 "
     "that a state 1 with its own law shares with states 2-4, and the realised tau of state 1 of an S3 cell at its "
     "latent effect, are not computed; written before any simulation replicate ran"),
    ("int_c1_taucal_6", "module_design",
     "sim.cond_taucal, 'a tau above the value reached at tau_lat = 1.5 runs at 1.5, each reported with its realised "
     "value', applied as written: on the design values the four targets with tau = 0.20 lie above that value and run "
     "at tau_lat = 1.5, with a realised scale-O tau of 0.170 (rho0 = 0) and 0.166 (rho0 = 0.3) at the median pair "
     "and of 0.088 and 0.089 at the low pair; the 42 cells of S0 with tau = 0.20 keep their cell ids "
     "(sim/cond/calibrate.py). Not taken: a wider range for tau_lat, which the key does not allow.",
     "changes what the rows of the tau = 0.20 cells of S0 describe (class P; among them two M1 rows): a realised "
     "heterogeneity of about 0.17, which the tables print and the paper states next to the nominal value; written "
     "before any simulation replicate ran"),
    ("int_c1_taucal_7", "module_design",
     "sim.cond_taucal, the same passage, for the two targets with tau = 0.10 at the low pair: both lie above the "
     "value reached at tau_lat = 1.5 and run at 1.5, with a realised scale-O tau of 0.088 (rho0 = 0) and 0.090 (rho0 "
     "= 0.3); the targets with tau = 0.05 at the low pair are reached (0.053 and 0.052) (sim/cond/calibrate.py). Not "
     "taken: as in row int_c1_taucal_6.",
     "changes what 20 cells of S0 describe, the low-pair cells with tau = 0.10 at J = 4, 5, 8, 12 and 16, 12 of them "
     "rule cells and 8 check cells of cond.j_min_rule, and 6 of the 20 also veto cells of cond.l_scale_switch on "
     "scale L: the 'tau <= 0.10' of the rule is met there at a realised tau of about 0.09, which the paper states "
     "with the result of the rule; written before any simulation replicate ran"),
    # sim/cond/truth.py: true estimands, reachability
    ("int_c1_truth_1", "module_design",
     "sim.cond_truth, 'delta = 0 on every scale in S0 (identical marginals and correlations)' and 'scales O and D: "
     "mu_k = the mean over donors ...': wherever the states of a cell have one law (S0, the S1 baseline, the run "
     "arm, both misspecification arms, the lib_nondom analysis of the compositional arm, S6 with Delta_ab = 0) delta "
     "is exactly 0 by construction, and mu_k on O and D is still computed by Monte Carlo, on 200 donors; the tables "
     "print the Monte Carlo SE of each true mean and true contrast next to the bias measured against it "
     "(sim/cond/truth.py; sim/cond/tables.py). Not taken: no true mean in those cells, or more truth donors for mu.",
     "can change the bias columns of mu-hat and their reading: the key bounds the SE of delta, not of mu, and in "
     "these cells the true mean has an SE of 0.004 to 0.012, so a bias of mu-hat within two such SEs is not one; no "
     "rate; written before any simulation replicate ran"),
    ("int_c1_truth_2", "module_design",
     "sim.cond_truth, '200 donors, doubled (up to 3,200) until the Monte Carlo SE of each delta_k ... is <= 0.002', "
     "and the same rule of sim.cond_s5: the rule looks at every scale that the cell computes by Monte Carlo, in S5 "
     "at scales O and L, where a truth unit has a scale-L statistic only when V-hat > 0 and R-hat >= 0.1 hold for "
     "both genes; in the misspecification arms, where every delta is 0, the donors are also doubled until the SE of "
     "mu_k on scale L is at most 0.002, without a flag (sim/cond/truth.py; sim/cond/s5.py). Not taken: the bound "
     "applied to scale O only, or 200 donors in the misspecification arms.",
     "can change the precision of the truths (the scale-L truths of the 8 misspecification cells and of the S5 "
     "profiles; the scale-O truths only gain precision) and the cost of the truth runs, no claim; written before any "
     "simulation replicate ran"),
    ("int_c1_truth_3", "module_design",
     "sim.cond_truth, 'reached by bisection on the latent effect ..., tolerance 0.002 on the scale-O delta': a "
     "bisection on Delta in [0, atanh(0.95) - atanh(0.3)] runs at a fixed number of donors, starting at 200, and "
     "takes the first trial within 0.002 of the target; at its solution the Monte Carlo SE is checked, and above "
     "0.002 the donors are doubled (the first donors kept) and the bisection runs again, up to 3,200, where the cell "
     "runs and is flagged (sim/cond/truth.py, bisect_effect). Not taken: the bisection continued to a fixed latent "
     "width, or the doubling rule applied at every trial value.",
     "can change the solved latent effect of an S3 or S4a cell within the tolerance: near the attenuation ceiling "
     "the scale-O delta is flat in Delta, so S3 cells of one target delta_1 carry different latent effects and "
     "scale-L true effects that differ by up to 10%; the tables print the true delta of every row; written before "
     "any simulation replicate ran"),
    ("int_c1_truth_4", "module_design",
     "sim.cond_truth, 'if it is below the target at the median pair, the cell runs at the high pair ...; if it is "
     "below the target there too, the cell is recorded as unreachable ... and not run': the scale-O delta at the "
     "largest latent effect is computed once per truth stream, at the median pair and, where a target exceeds it, at "
     "the high pair, and is compared with the target as it stands, without a margin for its Monte Carlo SE, which is "
     "written next to it (sim/cond/calibrate.py, reach_rows). Not taken: a margin of two SEs.",
     "can change which S3 cells run at the high pair or not at all (row int_c1_s3_2); written before any simulation "
     "replicate ran"),
    ("int_c1_s3_2", "module_design",
     "sim.cond_s3, 'unreachable cells are listed and not run', with the reachability rule of sim.cond_truth applied "
     "as written (row int_c1_truth_4): on the design values the largest scale-O delta_1 is about 0.17 at the median "
     "pair and 0.28 to 0.29 at the high pair, so the cells with delta_1 = 0.05 and 0.15 run at the median pair, the "
     "20 cells with delta_1 = 0.20 (18 full-donor, 2 half-donor) at the high pair, and the 20 cells with delta_1 = "
     "0.30 (18 full-donor, 2 half-donor) are unreachable, listed in sim_cond_calibration.csv and not run "
     "(sim/cond/calibrate.py; sim/cond/run.py). Not taken: a larger bound on |rho_1|, which the key does not allow.",
     "changes the power table: sim_cond_power.csv holds no S3 row at delta_1 = 0.30, and its rows at 0.20 are those "
     "of the high pair, whose realised heterogeneity is 1.6 to 1.7 times that of the cells at 0.05 and 0.15 (row "
     "int_c1_taucal_5), so power need not rise from 0.15 to 0.20; the paper states both; written before any "
     "simulation replicate ran"),
    ("int_c1_truth_5", "module_design",
     "sim.cond_truth, 'the attenuation ceiling (the scale-O delta at |rho_1| = 0.95 from rho0 = 0.3, at the low, "
     "median and high pairs) is reported', silent on the tau_lat of its units: each ceiling is computed at the "
     "tau_lat of the target (tau, rho0 = 0.3) of its own pair where that pair has a target (the low pair, whose "
     "target with tau = 0.10 runs at the bound 1.5) and at that of the median-pair target elsewhere (the high pair), "
     "as a cell at that pair would run; the tau_lat used is written next to the ceiling (sim/cond/calibrate.py, "
     "ceiling_rows). Not taken: the median-pair tau_lat at every pair.",
     "can change the column ceiling_low of the S3 rows: on the design values 0.071 at tau = 0.10, where the "
     "median-pair tau_lat gives 0.092, and 0.093 at tau = 0.05; no S3 cell runs at the low pair, so no cell, truth "
     "or rate changes; written before any simulation replicate ran"),
    ("int_c1_truth_6", "module_design",
     "sim.cond_truth, 'the range of rejection rates implied by delta_1 +- 2 truth SE (one-sided normal approximation "
     "with the cell's mean CR2 se)': the two ends are Phi((|delta_1| +- 2 SE - m) / mean se - z_0.95), which is 0.05 "
     "at the boundary, with the mean CR2 se over the decided replicates of the scale-O row (sim/cond/truth.py, "
     "treat_boundary_range; sim/cond/tables.py). Not taken: the mean se over every replicate with a fit.",
     "can change the range printed on the TREAT-O row of the 4 boundary cells of S3, no rate; written before any "
     "simulation replicate ran"),
    # sim/cond/replicate.py, sim/cond/tables.py: analysis of a replicate and summary tables
    ("int_c1_eligibility_2", "module_design",
     "sim.cond_generator, 'analysed with the application code', with cond.eligibility, '>= J_min donors "
     "(app.cond_j_min)': in the scenarios of step 1 no J_min is applied, because they run before J* exists and the J "
     "= 4 cells lie below every candidate; on scales O and D a state enters the fit when at least 2 of its donors "
     "have an eligible unit, the least that the CR2 covariance needs, in the cell-level scenarios, in S4a and in the "
     "oracle analysis of S6; the block rules (at least 50 cells, detection of both genes) are applied again in the "
     "analysis (sim/cond/replicate.py, MIN_DONORS). Not taken: J donors (the design value) or min(J, 5), or the "
     "state kept and the fit left to fail.",
     "can change a simulated number only in a replicate in which a donor-state is absent after 1,000 redraws or has "
     "no statistic, so that a state is short of donors (to be expected, if at all, at the low pair and nbar = 50); "
     "written before any simulation replicate ran"),
    ("int_c1_l_scale_switch_1", "module_design",
     "cond.l_scale_switch, 'a state is L-eligible when at least 5 of its donors have an L-eligible unit': the "
     "threshold of 5 donors holds on scale L in every cell of step 1, also outside the 66 cells that the rule reads "
     "(S2, S2b, S3, the compositional and misspecification arms, the other S0 cells), and on scale L2 of S1 with the "
     "eligibility of the L2 statistic, so that the scale-L rows of the J = 4 cells are never testable "
     "(sim/cond/replicate.py, L_MIN_DONORS). Not taken: min(J, 5) or J outside the cells of the rule.",
     "can change the scale-L rates of the cells outside the rule; the key settles the cells of the rule; written "
     "before any simulation replicate ran"),
    ("int_c1_l_scale_switch_2", "module_design",
     "cond.l_scale_switch, 'an L-eligible unit (V-hat > 0 and R-hat >= 0.1 for both genes)', with "
     "cond.unit_variance, 'with G' < 10 the block is ineligible for that edge and scale': a unit counts as "
     "L-eligible, towards the 5 donors and as a row of the fit, when its block passes V-hat > 0 and R-hat >= 0.1 for "
     "both genes, its statistic exists and at least 10 delete-group values exist (sim/cond/replicate.py). Not taken: "
     "the donors counted by the block rule alone, with only the row dropped.",
     "can change, marginally, the L-testability of a replicate that holds a unit with fewer than 10 defined "
     "delete-group values, in the cells that cond.l_scale_switch reads as elsewhere; written before any simulation "
     "replicate ran"),
    ("int_c1_j_min_size_1", "module_design",
     "sim.cond_j_min_size, 'in the J = 4 cells the df < 4 rule is not applied' and its 'named exception ... for the "
     "J = 4 rule cells': the exception holds for the M2-O contrast t of state 1 in the 30 rule cells with J = 4 "
     "only, whose records are stored as decided at any df; TREAT, the omnibus, scales D and L, PB1 and the 22 other "
     "cells with J = 4 (6 of S0 at tau = 0.20, 16 of S3) keep the floor of 4 degrees of freedom; every contrast, "
     "TREAT and omnibus row of the tables prints the rate at any df, with its limits, and the testable count next to "
     "the application's reading (sim/cond/replicate.py; sim/cond/tables.py). Not taken: no df filter for any row of "
     "a cell with J = 4.",
     "can change the reported rate of the J = 4 rows outside the rule, whose application reading has almost no "
     "testable replicate (with the weights of the fit a J = 4 contrast can pass df 4 in a few replicates); not the "
     "rule; written before any simulation replicate ran"),
    ("int_c1_j_min_size_2", "module_design",
     "sim.cond_j_min_size, 'a testable replicate with a failed fit or a non-finite statistic counting as a "
     "rejection': a fit that fails has no df, so its testability is unknown, and its replicate is counted as "
     "testable with a failure; a contrast with df >= 4 (or read without the floor) whose statistic does not exist is "
     "a failure, and with df < 4 it is untestable whether or not the statistic exists (sim/cond/replicate.py, "
     "contrast_record). Not taken: a failed fit counted as untestable.",
     "can change the counts n_decided and n_failed of the rule rows of sim_cond_switch_inputs.csv if a fit ever "
     "fails, towards the protected value; written before any simulation replicate ran"),
    ("int_c1_s0_dvar_1", "module_design",
     "sim.cond_s0, 'outputs per cell, scale and method: ... D-var ratios', with cond.diagnostics, 'ratio of the mean "
     "estimated within-unit variance to the Monte Carlo variance of zeta-hat': per scale of an S0 cell (O; D and L "
     "where they run) five rows give the mean of each variance estimate over the eligible units of all replicates "
     "read, divided by the variance of z over units and replicates less the between-donor variance of the scale's z, "
     "with the replicate bootstrap on <cell label>.mcboot.dvar (sim/cond/replicate.py; sim/cond/tables.py). Not "
     "taken: scale O only, the tau = 0 cells only, or D-var ratios in sim.cond_dvar alone.",
     "can change fifteen descriptive rows per S0 cell that no rule and no macro reads; at large tau and nbar the "
     "denominator is a small difference of two numbers, one of which carries the tolerance of its calibration, and "
     "the bootstrap interval does not hold that error; written before any simulation replicate ran"),
    ("int_c1_s0_dvar_2", "module_design",
     "sim.cond_taucal, which calibrates the heterogeneity on scale O only ('the scale-O donor-state z at large n'), "
     "for the D-var ratios of row int_c1_s0_dvar_1: the between-donor variance taken out is, on scale O, the square "
     "of the cell's realised tau; on scale L, the variance over b + u ~ N(0, tau_lat^2) of the Fisher z of "
     "rho_lambda, by the 40-node rule with which sim.cond_truth defines mu^L; on scale D, the variance over the "
     "truth donors of the z of a 10,000-cell unit, from the stored truth of the cell, less 1/(10,000 - 3), floored "
     "at 0 (sim/cond/tables.py, scale_heterogeneity). Not taken: no ratio on D and L, the scale-O tau^2 on every "
     "scale, or a calibration run of its own for scale D.",
     "can change the ten D-var rows of scales D and L of each S0 cell (descriptive): the scale-L heterogeneity is 10 "
     "to 14 times the scale-O tau^2 at tau = 0.05 and the scale-D value carries a relative error of about 10%, so "
     "these rows are to be read in the tau = 0 cells; written before any simulation replicate ran"),
    ("int_c1_s1_3", "module_design",
     "sim.cond_s1, 'under (iv), and on O and D under every factor, the estimand itself changes ..., so the rejection "
     "rate is reported as the artefactual-conditionality rate, with the band label', with sim.cond_metrics, 'a "
     "rejection rate at a latent null whose true delta on that scale is not 0': no key gives a truth on scale L2; "
     "under the generator the L2 statistic estimates the latent correlation itself, which sigma does not enter, so "
     "its true delta is exactly 0 in every S1 cell, factor (iv) included, and the M2-L2 rates of the 3 cells of "
     "factor (iv) are sizes with the Bradley label; the list of the key is read as naming the scales on which (iv) "
     "changes the estimand, O, D and L (sim/cond/truth.py, mu_l2; sim/cond/tables.py, null_kind). Not taken: band "
     "labels on L2 under (iv), or no truth on L2.",
     "can change the kind of label and the column true_delta of the M2-L2 rows of S1 (contrast t, TREAT and "
     "omnibus); no macro reads them; written before any simulation replicate ran"),
    ("int_c1_metrics_1", "module_design",
     "sim.cond_metrics, 'label (the Bradley, band, coverage or three-way label that this key assigns ...), where "
     "defined', for the rows that the key does not list: Bradley labels for the S1 baseline on every scale, for S1 "
     "factors (i)-(iii) on L and L2 and for S2 on L (true delta 0); band labels for S1 on O and D under a factor, "
     "under (iv) also on L, for S2 on O and D, for S2b and for the lib_all analysis; a TREAT or omnibus row takes "
     "the kind of its cell and scale and a comparator row that of scale O; no label for the S3 rows except the "
     "TREAT-O boundary size, nor for the FWER, FDR and power rows of S4a and S4b (sim/cond/tables.py, null_kind; "
     "sim/cond/s4b.py). Not taken: band labels for every S1 row, or Bradley labels on the FWER rows.",
     "can change the kind of label of rows that no macro reads; a TREAT row of a strict-null cell reads "
     "'conservative' by construction, its interval null being interior at delta = 0, so a count of labels over a "
     "table must filter by method; written before any simulation replicate ran"),
    ("int_c1_metrics_2", "module_design",
     "sim.cond_metrics, 'the calibrated sigma_g and m_g and the detection pair of the cell' and 'the cell's realised "
     "scale-O tau, tau_b': the columns hold the values of the cell's own law, the parameters that the generator "
     "takes for it (in a misspecification cell the log-means solved for its arm); where state 1 follows another law "
     "than states 2-4 (the S1 factors, S2, S2b) the plain columns are those of states 2-4 and the columns with the "
     "suffix _state1 those of state 1; tau and tau_b are the realised values of row int_c1_taucal_5, with the flag "
     "tau_calibrated (sim/cond/tables.py, calibration_values). Not taken: the values of the detection pair in every "
     "scenario, or the design tau in the size formula.",
     "can change the printed columns and the cond.size_formula predictions, which move with the realised tau and "
     "tau_b of the cell's law (among them those of the 9 S1 cells of factors (i) to (iii)); no rate; written before "
     "any simulation replicate ran"),
    ("int_c1_metrics_3", "module_design",
     "sim.cond_metrics, 'printed next to its true delta', for the rows of other methods than M2: M0, M0b and PB1 are "
     "printed next to the scale-O true delta of their state, memento (scale raw) next to that of scale O, the tests "
     "of state 1 against state 2 next to mu_1 - mu_2, and an omnibus next to none (sim/cond/tables.py). Not taken: "
     "no true delta for the comparators.",
     "can change the column true_delta of the comparator rows, no rate; written before any simulation replicate ran"),
    ("int_c1_metrics_4", "module_design",
     "sim.cond_metrics, 'coverage and mean width of the nominal 95% CI for the true delta ..., and bias and RMSE' "
     "and '5/25/50/75/95% df quantiles': coverage, width and the mean CR2 se use the replicates that enter the n of "
     "the row's rate; bias, RMSE and the df quantiles use every replicate with a fit, also below the df floor; "
     "mu-hat is the mean of the tested state (sim/cond/tables.py). Not taken: testable replicates only for bias and "
     "df.",
     "can change the bias, RMSE and df-quantile columns in cells with untestable replicates (descriptive); written "
     "before any simulation replicate ran"),
    ("int_c1_metrics_5", "module_design",
     "sim.cond_metrics, 'l_elig_donors_median (the median over the cell's L-testable replicates of the number of "
     "donors with an L-eligible unit per L-eligible state)': the median over all pairs of an L-testable replicate "
     "and one of its L-eligible states; the distribution of state 1's count and the size by that number (5-7, 8-11, "
     ">= 12) that cond.l_scale_switch asks for are columns of the scale-L rows of state 1 in the summary tables "
     "(sim/cond/tables.py). Not taken: the mean over the states of a replicate first, then the median over "
     "replicates.",
     "can change the number printed as nCondLEligDonors (descriptive); written before any simulation replicate ran"),
    ("int_c1_metrics_6", "module_design",
     "sim.cond_metrics, 'the input table of sim.switch_register entries 1-3 is sim_cond_switch_inputs.csv' and "
     "'where defined, true_delta': the tables of step 1 write the rows of entries 1 and 2, and those of step 3 "
     "compute these rows again from the stored records and add the rows of entry 3; a complete cell whose scenario "
     "has a truth and whose truth is not stored is left out of the tables and named (sim/cond/run.py, tables). Not "
     "taken: rows merged with those of the file on disk, or rows written without the truth columns.",
     "can change what a table holds only when the commands are given out of order (the tables of step 1 written "
     "last) or the truth step did not finish for a cell; written before any simulation replicate ran"),
    ("int_c1_diagnostics_2", "module_design",
     "cond.diagnostics, 'D-att: observed-scale against latent correlation, with the E6 curve corr_obs = rho_lambda "
     "sqrt(R_a R_b), in simulation (S1)': on the scale-O contrast rows of sim_cond_scale.csv the curve is the tanh "
     "of the true mu^L of state 1 times sqrt(R_a R_b) with the reliabilities of state 1 under the cell's factor, "
     "printed as a correlation and as its Fisher z next to the mean of mu-hat and the true mu (sim/cond/tables.py). "
     "Not taken: the reliabilities of the median pair in every S1 cell, which no state has under a factor.",
     "can change the columns e6_corr and e6_z of the 12 S1 factor cells (descriptive, no macro); written before any "
     "simulation replicate ran"),
    # sim/cond/s4a.py: the multi-edge check S4a (and the power rows of S4a and S4b)
    ("int_c1_s4a_1", "module_design",
     "sim.cond_s4a, 'a bipartite graph of 20 TFs and 100 targets, drawn once (stream sim.cond.s4a.graph)' and 'drawn "
     "so that no target holds two non-null edges (stream sim.cond.s4a.truth)': the graph deals a shuffled list of "
     "the 200 TF slots two to a target and draws a deal again as a whole when a target gets one TF twice; the first "
     "60 targets of a random permutation carry a non-null edge, the first 20 at 0.15 and the next 40 at 0.05, each "
     "on one of its two edges at random, and both effects are positive (sim/cond/s4a.py). Not taken: another sampler "
     "of the graph, 60 edges drawn at random and drawn again when two share a target, or negative effects.",
     "can change which graph and which non-null edges S4a has, no claim; written before any simulation replicate ran"),
    ("int_c1_s4a_2", "module_design",
     "sim.cond_s4a, 'per edge and donor-state beta = tanh(atanh(0.3) + b_j + u_jk)': b and u are drawn for each "
     "edge, b per donor and edge and u per donor-state and edge, each with variance tau_lat^2/2 at the tau_lat of "
     "the target (tau = 0.05, rho0 = 0.3, median pair) (sim/cond/s4a.py). Not taken: one b_j and one u_jk for all "
     "200 edges.",
     "can change the dependence between the edges of a replicate and so the spread of its FDP; written before any "
     "simulation replicate ran"),
    ("int_c1_s4a_3", "module_design",
     "sim.cond_s4a, 'a donor-state with beta_a1^2 + beta_a2^2 >= 0.95 is redrawn (counted)': the rule is applied per "
     "unit and target; the two u of that target's edges are drawn again from the continuing data stream, b is kept "
     "and the other targets of the unit are not touched; after 1,000 rounds a pair that still fails makes its unit "
     "absent; the truth units apply the same rule, so that a true delta is that of the law which the data follow "
     "(sim/cond/s4a.py). Not taken: b drawn again too, the whole unit drawn again, or truths without the rule.",
     "can change the law of the coefficients near the bound: at the coefficient solved for delta_1 = 0.15 (0.908) "
     "43% of the truth donors have that target redrawn at least once, so the heterogeneity of such an edge in state "
     "1 is that of a truncated law and not the calibrated 0.05; it is not computed; written before any simulation "
     "replicate ran"),
    ("int_c1_s4a_4", "module_design",
     "sim.cond_s4a, cell (B) and its metrics 'per-edge size of the null edges' and the FDR 'of the point-null HTZ BH "
     "family': the redraw rule acts on the two coefficients of a target together, so the other edge of a target that "
     "holds a non-null edge has smaller accepted coefficients in state 1 and a true contrast that is not 0 (true "
     "scale-O delta_1 -0.020 next to a 0.15 edge and -0.001 next to a 0.05 edge, computed on the truth units of the "
     "solved edge); these 20 and 40 edges are classes of their own with their truths, the null edges of the size row "
     "are the 80 edges whose target holds no effect, and an edge is a true point null only when its truth is 0 by "
     "construction, while in the interval-null families such an edge stays a null as long as its truth lies within "
     "the margin (sim/cond/s4a.py). Not taken: these 60 edges counted as null edges, or only the u of the solved "
     "edge drawn again, which is another redraw law than the key states.",
     "can change the size of the null edges of cell B (140 edges pooled otherwise, 60 of them not null) and the "
     "false calls, realised FDR and power of its point-null family; written before any simulation replicate ran"),
    ("int_c1_s4a_5", "module_design",
     "sim.cond_s4a, 'each reached by bisection on the state-1 beta': one bisection per effect size, not per edge: "
     "every edge of a size takes the same state-1 beta (0.908 for 0.15 and 0.516 for 0.05 on the design values), "
     "solved on truth units of 10,000 cells on the real graph in which one edge carries the coefficient "
     "(sim/cond/s4a.py). Not taken: 60 bisections, each on its own edge.",
     "can change the true delta_1 of an edge by less than the tolerance of 0.002 (edges differ only in which other "
     "genes of the library load on their TFs); written before any simulation replicate ran"),
    ("int_c1_s4a_6", "module_design",
     "sim.cond_s4a, 'the reachability rule of sim.cond_truth (bound beta_a1^2 + beta_a2^2 = 0.95; a fallback to the "
     "high pair applies to every gene of the arm)': the largest state-1 beta is sqrt(0.95 - 0.3^2) = 0.927, the "
     "other edge of the target at its null value; the scale-O delta_1 there is computed with S4a units of 120 genes "
     "and compared with the targets without a margin, and this check, not the one that step 0 makes with units of "
     "one pair, decides; 'the arm' is read as the scenario, so a fallback would move both cells to the high pair; on "
     "the design values the largest delta_1 is 0.156 (Monte Carlo SE 0.002) and both cells run at the median pair "
     "(sim/cond/s4a.py; sim/cond/run.py). Not taken: the fallback for cell B alone, or a margin of two SEs.",
     "can change the detection pair of both S4a cells and whether cell B runs; the largest delta_1 lies 0.006, about "
     "three Monte Carlo SEs, above the target 0.15; written before any simulation replicate ran"),
    ("int_c1_s4a_7", "module_design",
     "sim.cond_s4a, 'per-edge size of the null edges (replicate-clustered interval)': one row per class of edges "
     "gives the rejection rate of the state-1 contrast t pooled over the edges of the class and the replicates, with "
     "the Korn-Graubard interval of shared.mc_interval whose cluster is the replicate, on which the Bradley label of "
     "the null class rests, next to the replicate-bootstrap interval and the smallest and largest per-edge rates "
     "(sim/cond/s4a.py). Not taken: mean +- 1.96 SD / sqrt(R) of the per-replicate shares, or one row per edge.",
     "can change the limits and so the label of the size of the null edges in sim_cond_power.csv; written before any "
     "simulation replicate ran"),
    ("int_c1_s4a_8", "module_design",
     "sim.cond_metrics, 'rejection rate at alpha = 0.05 (a size under a null, power otherwise)' and 'TREAT rejection "
     "rate', for the S4a rows: each class of edges has rows for the contrast t of state 1, TREAT of state 1 and the "
     "omnibus, next to its true delta_1; the kind of a TREAT row follows TREAT's own null |delta_1| <= m, so a class "
     "whose true delta_1 lies within the margin (the null class, both classes of row int_c1_s4a_4, delta_1 = 0.05) "
     "carries no Bradley label and is not printed as a power, and the class at 0.15 is a power (sim/cond/s4a.py). "
     "Not taken: a Bradley label on the TREAT row of the null class with the TREAT row of delta_1 = 0.05 read as a "
     "power, or the contrast t alone.",
     "can change the label column and the row set of the S4a part of sim_cond_power.csv; written before any "
     "simulation replicate ran"),
    ("int_c1_s4_power", "module_design",
     "sim.cond_s4b, 'power by |delta| and donor-count band', and sim.cond_s4a, 'the realised FDR (mean FDP) and "
     "power': power is counted over the false null hypotheses inside a family, that is among its testable tests, and "
     "pooled over the replicates with the Korn-Graubard interval, the replicate as the cluster: for the meaningful "
     "calls by the true |delta| of the contrast (0.2, 0.3 and also 0.15, the other two states of a three-state edge "
     "with a state at 0.3) and by the donor-count band of its edge-state, for the stage-1 selections and the "
     "point-null family by the |mu| and the band of the shifted state of the edge; rows with the cell id T2+T3 pool "
     "both cells (sim/cond/s4b.py; sim/cond/s4a.py). Not taken: all false nulls, testable or not, in the "
     "denominator, or the mean of per-replicate powers.",
     "can change the power rows of sim_cond_fdr.csv, among them the value of the macro nCondSfourbPower, and the "
     "intervals of the S4a powers; written before any simulation replicate ran"),
    # sim/cond/s6.py: cluster-then-test
    ("int_c1_s6_1", "module_design",
     "sim.cond_s6, 'k-means with k = 4 (n_init = 10, stream <data stream>.kmeans)': the k-means of scikit-learn "
     "1.7.2 with its defaults (k-means++ starts, Lloyd iterations, at most 300), seeded by one integer drawn from "
     "the stream and run on one thread, on the scores of the first 10 components of an exact singular value "
     "decomposition of the standardised matrix (sim/cond/s6.py, kmeans). Not taken: a kernel of the module's own.",
     "can change the clusters of every S6 replicate and so the cluster-then-test rows, which two licensed sentences "
     "read; written before any simulation replicate ran"),
    ("int_c1_s6_2", "module_design",
     "sim.cond_s6, 'units = donor x cluster with >= 50 cells, edge-states with >= 8 donors with a unit': a cluster "
     "unit has no cell cap and must pass the detection rule for both genes; a donor x cluster group below 50 cells "
     "is no unit and its cells are counted; a cluster is an edge-state when at least 8 donors have a unit that "
     "passes the block rules, counted before asking whether the statistic exists; the contrast is untestable when "
     "the cluster matched to true state 1 is no edge-state, when fewer than two clusters are, or below 4 df; the "
     "rule of 8 donors is not applied to the oracle analysis, whose states have 16 donors by design "
     "(sim/cond/s6.py). Not taken: a cap at 500 cells, or only the units with a statistic counted towards the 8 "
     "donors.",
     "can change which replicates have a cluster test, and its value, behind the paired difference that two licensed "
     "sentences read; written before any simulation replicate ran"),
    ("int_c1_s6_3", "module_design",
     "sim.cond_s6, 'the misclassification rate; and the within-cluster against within-true-state correlation': the "
     "misclassification rate of a replicate is the share of all cells whose cluster is not the one matched to their "
     "true state, reported as its mean over the replicates with the replicate-bootstrap interval; the correlation "
     "rows give the mean scale-O Fisher z over the cluster units and over the true-state units, for state 1 and for "
     "all states, with their paired difference; TREAT and the omnibus are printed for both analyses next to the "
     "contrast t (sim/cond/s6.py). Not taken: mean +- 1.96 SD / sqrt(R) for the misclassification rate, or the "
     "stage-2 state means for the correlation rows.",
     "can change descriptive rows of sim_cond_cluster.csv, no rule and no macro; written before any simulation "
     "replicate ran"),
    # sim/cond/s4b.py: multiplicity at application scale
    ("int_c1_s4b_1", "module_design",
     "sim.cond_s4b, 'X_r ~ chi^2_19 (stream <data stream>.vhat)': one chi-square value per edge and unit, that is "
     "per unit value zeta_r, drawn in one call (sim/cond/s4b.py). Not taken: one value per unit, shared by all edges "
     "of the unit.",
     "can change the noise of the working variances in the four S4b cells that cond.fdr_claim_rule reads; written "
     "before any simulation replicate ran"),
    ("int_c1_s4b_2", "module_design",
     "sim.cond_s4b, 'T1 20% of edges with one uniformly drawn eligible state at mu = +-0.05 ...; T2 = T1 plus 5% of "
     "edges with one state at mu = +-0.2 or +-0.3 (equal shares) ...; disjoint edge draws, stream <data "
     "stream>.truth': the shares of |E1(J*)| are rounded half up; the truth is drawn anew in every replicate, the "
     "stream being that of the replicate; the first entries of a permutation of the edges are the sub-margin edges "
     "and the next the large ones, each with a uniformly drawn state and a fair sign, half of the large effects at "
     "0.2 and half at 0.3; 'T1 plus' is read as the law of T1 plus the large edges, T2 and T3 drawing their own 20% "
     "(sim/cond/s4b.py). Not taken: one truth per cell, drawn once.",
     "can change the law of FDP_r in the cells T1 to T3 that cond.fdr_claim_rule reads; written before any "
     "simulation replicate ran"),
    ("int_c1_s4b_3", "module_design",
     "sim.cond_s4b, 'nearest to the block in |log n - log n_l|, then in max(|d_a - d_TF,l|, |d_b - d_target,l|) ..., "
     "ties to the smaller ratio': the choice is lexicographic over the 28 D-var cells with rho = 0, two distances "
     "within 1e-12 counting as a tie, and d_a and d_b of the cells named low and median are the rounded pairs of the "
     "calibration table (sim/cond/s4b.py). Not taken: the literal floating-point comparison, under which a tie such "
     "as |0.05 - 0.125| against |0.2 - 0.125| is decided by rounding.",
     "can change, marginally, which D-var cell gives the kappa_l of a block at an exact tie of the detection "
     "distance; written before any simulation replicate ran"),
    ("int_c1_s4b_4", "module_design",
     "sim.cond_s4b, 'shared by every edge of TF a (F) or of target b (G) in that unit, donor-state or donor': units, "
     "donor-states and donors are global over the edges, a unit being identified by its donor, tissue and state also "
     "where two edges use different label blocks of it; F is drawn for every (TF, unit) and G for every (target, "
     "unit) of the design, used by an edge or not (sim/cond/inputs.py; sim/cond/s4b.py). Not taken: a unit "
     "identified by its set of label blocks, or draws only for the combinations in use.",
     "can change, marginally, which edges share the unit-level noise in the 26 of 502 units with more than one label "
     "block, and the seeds of every S4b replicate (same law); written before any simulation replicate ran"),
    # sim/cond/s5.py: the plasmode on the real design
    ("int_c1_s5_1", "module_design",
     "sim.cond_s5, 'the state's empirical library distribution': the in-cap cells of the profile's passing label "
     "blocks of the state, each distinct value of lib_raw_nondom with its share, without binning (sim/cond/s5.py). "
     "Not taken: all eligible cells of the state, whatever their block.",
     "can change the solved m and sigma of every gene and state of a profile; written before any simulation "
     "replicate ran"),
    ("int_c1_s5_2", "module_design",
     "sim.cond_s5, 'm and sigma are solved so that the simulated in-cap detection ... equal the profile gene's "
     "state_genes detection': a detection target above 1 - 1e-6 is solved at 1 - 1e-6, since no finite m gives a "
     "detection of 1 (the lung states hold such values) (sim/cond/s5.py). Not taken: the profile dropped.",
     "can change, marginally, the marginals of such a gene and state; written before any simulation replicate ran"),
    ("int_c1_s5_3", "module_design",
     "sim.cond_s5, 'with common random numbers across the profile's states': per truth donor the six normal effects, "
     "and per cell two normals and three uniforms, are shared by all states, and the library of a cell in a state is "
     "read at the cell's uniform from the state's cells in increasing order of library, a draw with replacement that "
     "is monotone across states and keeps the two libraries of a real cell together (sim/cond/s5.py). Not taken: "
     "independent library draws per state.",
     "can change the seeds and the Monte Carlo error of the true contrasts of the profiles, not their expectation; "
     "written before any simulation replicate ran"),
    ("int_c1_s5_4", "module_design",
     "sim.cond_s5, 'the true contrasts delta_k (state k against the unweighted mean of the profile's other eligible "
     "states)', for a fit that holds fewer states: the true value compared with a contrast is recomputed from the "
     "true state means among the states of that fit, which equals the stored delta_k when every state is in the fit "
     "(sim/cond/s5.py). Not taken: the stored delta_k whatever the fit holds.",
     "can change the coverage rows of scale L, whose set of L-eligible states changes from replicate to replicate, "
     "and those of scale O only when a label block is absent; written before any simulation replicate ran"),
    ("int_c1_s5_5", "module_design",
     "sim.cond_s5, 'atanh rho = atanh(0.3) + b_j + u_jk + g_jtk + h_run, with b, u and g ~ N(0, tau_lat^2/2) for the "
     "tau_lat of tau = 0.05 at the median pair': one h per real 10X run id of the profile, shared by every label "
     "block and state that holds cells of the run, b per donor, u per donor-state and g per unit (donor, tissue, "
     "state); tau_lat is that of the target with rho0 = 0.3, the base correlation of S5, and tau_run,lat that of the "
     "run-arm target 0.02 (sim/cond/s5.py). Not taken: an h per label block and run, or the target with rho0 = 0.",
     "can change the covariance between the states of a donor and the latent heterogeneity of every S5 replicate; "
     "written before any simulation replicate ran"),
    ("int_c1_s5_6", "module_design",
     "sim.cond_s5, 'analysed exactly as the application on scales O and L': a state enters the fit of a scale when "
     "at least J* donors (4 in the lung-like arm) have a value on that scale, which on scale L is the rule of "
     "cond.eligibility with J_min = J*, and a fit needs two such states; scale D is not analysed (sim/cond/s5.py). "
     "Not taken: 5 donors on scale L, as the scenarios of step 1 read cond.l_scale_switch.",
     "can change the scale-L rows of sim_cond_plasmode.csv; written before any simulation replicate ran"),
    ("int_c1_s5_7", "module_design",
     "sim.cond_s5, 'for K_e = 2 the two contrasts count once': of the two contrasts of a fit with two states the "
     "first counts, for M2, M0 and M0b alike; in the alt arm that one test counts as the test of the shifted state "
     "when either state is shifted; the replication count of the lung-like arm counts every edge-state, as cond.lung "
     "does (sim/cond/s5.py). Not taken: both tests of M0 and M0b counted, or the second contrast.",
     "can change the denominators of the pooled rates of M0 and M0b and of the alt arm; written before any "
     "simulation replicate ran"),
    ("int_c1_s5_8", "module_design",
     "shared.mc_interval, named exception (1), 'in the S5 null arm ... the cluster is the profile', with "
     "sim.cond_metrics: every pooled rate of S5 takes the profile as its cluster, the non-coverage rows of the M2-O "
     "interval and of the HTZ region that the exception names and also the rejection rates against 0, the alt arm "
     "and the lung-like arm, whose replicates share the design of a profile in the same way (sim/cond/s5.py). Not "
     "taken: the replicate as the cluster outside the two named rows.",
     "can change the limits and labels of those rows of sim_cond_plasmode.csv; written before any simulation "
     "replicate ran"),
    ("int_c1_s5_9", "module_design",
     "sim.cond_s5, 'results by donor-count band of the edge-state ... and by K_e class', with sim.cond_metrics for "
     "the labels: the rows are the margins all, per donor-count band and per K_e class, not their cross, an empty "
     "one being left out; in the null arm the rejection rates against 0 of every method carry band labels and the "
     "non-coverage rows the coverage label on the non-coverage scale; the alt arm has rows for the shifted state and "
     "for the other states, without a label and without coverage rows, because the stored truths are those of a "
     "constant latent correlation; the replication rate of the lung-like arm has no label (sim/cond/s5.py). Not "
     "taken: the cross of bands and classes, or coverage rows in the alt arm.",
     "can change the row set and the label columns of sim_cond_plasmode.csv; no rule reads them, the rule reading "
     "the companion table; written before any simulation replicate ran"),
    ("int_c1_s5_10", "module_design",
     "sim.cond_s5, 'alpha, b, u, g and h drawn from their laws below, with common random numbers across the "
     "profile's states', for the truth units of row dev_s5_truth_units: a truth donor takes in each state the design "
     "of the real donor at the quantile of one uniform among the state's donors, the same uniform in every state, "
     "with 10,000 cells per label block; its b, u and g are shared by all its units and states, each 10X run of a "
     "donor-state has its own h, and the uniform and the further h come from the sub-stream block of the truth "
     "stream (sim/cond/s5.py). Not taken: the real donors taken in turn, one unit per block of every real donor, or "
     "one g per unit.",
     "can change the Monte Carlo error of the true contrasts under that reading, not their expectation (a g shared "
     "by the units of a truth donor leaves the expected donor-state value unchanged); written before any simulation "
     "replicate ran"),
    # sim/cond/rules.py, sim/cond/run.py: the switching rules and the command line
    ("int_c1_fdr_claim_rule_1", "module_design",
     "cond.fdr_claim_rule, 'the replicate-bootstrap 95% percentile upper limit of the realised FDR': the upper limit "
     "is the upper end of the 95% percentile interval, the 0.975 quantile of the 2,000 resampled means, computed by "
     "the convention of row int_c1_mc_interval_1 on the streams that the key names (sim/cond/rules.py, fdr_claim). "
     "Not taken: the 0.95 quantile, or the upper order statistic.",
     "can change the five bootstrap limits that the rule compares with 0.075 (meaningful calls in T2 and T3, the "
     "point-null family in T1, T2 and T3); the reading taken is the more protected one; written before any "
     "simulation replicate ran"),
    ("int_c1_fdr_claim_rule_2", "module_design",
     "cond.fdr_claim_rule, 'a replicate whose analysis failed counts as an event ... FDP_r = 1 in the bootstrap "
     "cells, a non-coverage of each of its testable contrasts in S5 and a non-coverage of its HTZ region': in S4b, "
     "when the fit of an edge fails or a testable test of an edge has no statistic, the tests of that edge leave the "
     "families, the screen runs on the others and the replicate counts as one with a false call and takes FDP_r = 1; "
     "in S5 a replicate with a failed fit, or in which a testable contrast or the testable omnibus has no statistic, "
     "counts every testable contrast as not covering and its region, when testable, as not covering, the contrasts "
     "and the region of a failed fit all counting as testable; the summary rows of these quantities (the FWER and "
     "FDR rows of sim_cond_fdr.csv, the two non-coverage rows of the S5 null arm) count such a replicate as the rule "
     "does, and the other rows of S4b and S5 leave it out (sim/cond/s4b.py; sim/cond/s5.py; sim/cond/rules.py). Not "
     "taken: each failed edge counted as one false call, or in S5 only the contrast without a statistic counted.",
     "can change, only if an analysis fails, the counts and limits that the rule reads, towards the protected value; "
     "no failure is expected, the values being continuous and every state having at least J* rows; written before "
     "any simulation replicate ran"),
    ("int_c1_j_min_size_3", "module_design",
     "sim.cond_j_min_size, 'if app.cond_j_min = 16 and J = 16 does not pass ...' and 'if app.cond_j_min = 5 and J = "
     "5 does not pass ...', with the protected value of sim.switch_register entry 1: a label 'size not verified' "
     "applies only at its own value, and the protected value 16 of an unevaluable entry 1 carries the J = 16 label "
     "if that check fails or did not run; clause (iii) of cond.fdr_claim_rule is then evaluated with that label "
     "(sim/cond/rules.py, j_min, evaluate). Not taken: no label on an unevaluable entry.",
     "can change clause (iii) of cond.fdr_claim_rule, in the unevaluable case of entry 1 only; written before any "
     "simulation replicate ran"),
    ("int_c1_switch_register_1", "module_design",
     "sim.switch_register, r_check, 'a check cell without a decided replicate (deferred, cut or not run) fails its "
     "check', silent on a named or veto row that is absent without a sim_cap row: such an absence makes its entry "
     "unevaluable with the protected value (J_min = 16; false; both members of entry 3 false), the rows that exist "
     "keeping their counts, limits and pass; all 90 rung cells are read, also when the J = 4 rung alone decides; an "
     "absent check cell fails its check and leaves the entry evaluated; the command that computes the provisional J* "
     "stops unless the 150 rule and check cells of S0 are complete, so it writes no J* from an unevaluable entry "
     "(sim/cond/rules.py; sim/cond/run.py, jstar). Not taken: the entry judged on the rows that exist.",
     "can change a setting on incomplete tables only (the protected value in place of the value of the rule); on the "
     "complete tables of the route of row proc_after_f1, in which no cell is cut, nothing; written before any "
     "simulation replicate ran"),
    ("int_c1_switch_register_2", "module_design",
     "sim.switch_register, outputs, 'outcome is one value per app key ...': entries 1 and 2 read 'evaluated'; entry "
     "3 reads 'restated by sim_cap_01' whenever it is evaluated, its rule reading the replicates r < 255 of T2 and r "
     "< 128 of T3 for both families as that row sets them, where sim.cond_s4b states 100 each; an entry with an "
     "absent row reads 'unevaluable' without a suffix, no sim_cap row deferring or cutting a C1 row "
     "(sim/cond/rules.py, READ_R; sim/cond/design.py). Not taken: 'evaluated' for entry 3, with the cap row named "
     "elsewhere.",
     "can change the outcome column of entry 3; the macro wCondFdrOutcome reads a restated entry as evaluated; "
     "written before any simulation replicate ran"),
    ("int_c1_switch_rules_1", "module_design",
     "sim.switch_rules (ii), 'a named or check cell whose decided fraction n_decided / R is below 0.5 fails the "
     "rule': R is the number of replicates of the row as the stage read them, a fraction of exactly 0.5 passes, and "
     "the clause applies to every named cell of entries 1 to 3: the rung and check cells, the 24 named cells of "
     "entry 2 (a cell without an L-testable replicate fails under this clause), T0 to T3 and the pooled S5 null arm, "
     "whose n_decided is the number of replicates with at least one testable contrast; veto cells are exempt "
     "(sim/cond/rules.py). Not taken: the clause only where the criterion of an entry repeats it (entries 1 and 2), "
     "or the R of the register as the denominator.",
     "can change a setting: clause (ii) of cond.fdr_claim_rule fails if fewer than half of the S5 null-arm "
     "replicates have a testable contrast, whatever its limit; written before any simulation replicate ran"),
]

# Process clauses of the keys that the C1 code does not implement (point (2) of proc_after_f1), by key
DEVIATIONS = [
    ("dev_c1_run_rules", "module_design",
     "sim.run_rules, with the same clauses of sim.cond_metrics; not implemented under row proc_after_f1: (i) 'the "
     "tables command refuses an incomplete block': the tables command writes the tables of the cells whose "
     "replicates are all stored, names every other cell and can be given while a step is incomplete; (ii) the "
     "content SHA-256 of each cell's replicate records and their canonical CSV form (the records of a cell are a "
     "folder of part files, the tables plain CSV), and the timing file 'read only after its block completes' (wall "
     "time and peak memory are kept with the records and two commands report them at any time); (iii) no code limits "
     "a test to 20 replicates, and the cluster wild bootstrap has no wildmeta fixture (it is tested against a refit "
     "of every bootstrap sample); (iv) the simulation stage does not call freeze_guard('F1'); (v) there are no "
     "timing-only datasets: a run limited to the first replicates of a cell uses their replicate streams and its "
     "records are kept.",
     "enforcement by code, no statistic: no simulated number, table value or rule changes; that no table is read "
     "before its step is complete rests on the order in which the commands are given, and the manuscript states that "
     "enforcement by code stopped at F1; clause (vi) holds, the run loop taking no replicate index at or above R; "
     "written before any simulation replicate ran"),
    ("dev_c1_cond_compute", "module_design",
     "sim.cond_compute with sim.cut_order and sim.budget, the timing rule of C1; not implemented under row "
     "proc_after_f1: 'a timing probe on synthetic data only' before the first replicate, the projection compared "
     "with 'the cap is 61 CPU-h', the three 'reductions, applied in this order' and the 'dated decision-log row' of "
     "each: no reduction is applied, so memento runs on its first 500 replicates, the S3 power cells at R = 500 and "
     "scales D and L on their first 500 replicates, as the design keys state; no cap, cut or deferral row is written "
     "by code; the limit of sim.streams, 'at most shared.max_heavy_processes processes', is kept by the operator, "
     "who starts two shard processes at most (the run loop counts none); a command reports the mean wall seconds per "
     "stored replicate and the CPU-hours done and still to run.",
     "enforcement by code only: every replicate count is that of its design key (T2 and T3 of S4b at the counts of "
     "row sim_cap_01), so no simulated number or table changes; a reduction, should one be wanted, would be an "
     "author's decision and a dev_ row of module after_f1; written before any simulation replicate ran"),
    ("dev_c1_cond_sequencing", "module_design",
     "sim.cond_sequencing; not implemented under row proc_after_f1: 'their content SHA-256 recorded' (no hash of the "
     "S0 tables); 'written to the stage meta' (the provisional J* is written, with the rows of the rule and its 150 "
     "input rows, to a JSON file of the simulation output folder, which step 3 reads; there is no stage meta); "
     "'refuses S4b, S5 or sim_assoc outputs made with another value' (nothing re-derives J* or refuses an output); "
     "'read by the content SHA-256 recorded in the design_sets stage meta' (the membership lists are read without a "
     "hash). The order of the steps is kept: step 0, the truths of the step-1 cells (computed by the calibration "
     "command before any replicate), the cells of step 1, J* from the stored records of the 150 rule and check cells "
     "of S0 by the function that evaluates sim.switch_register entry 1, then S4b and S5 at J*, the S5 truths first.",
     "enforcement by code only; J* is a function of the stored S0 records, so no simulated number changes; written "
     "before any simulation replicate ran"),
    ("dev_c1_design_inputs", "module_design",
     "sim.design_inputs with shared.edge_sets; not implemented under row proc_after_f1: 'every such stage refuses an "
     "input whose hash differs' and 'the outputs of (d) ... are read by the content SHA-256 recorded in their "
     "stage's meta': the design_sets stage and the C1 simulator read the pinned files at the paths that "
     "sim_design_inputs.csv lists without checking a hash (the pinning check, which existed at F1, verifies them on "
     "request), and the design_sets meta holds the date and the set sizes only; 'that the two-gene check of the data "
     "layer allowlists': no allowlist entry was added for the design_sets outputs. The design_sets stage of C1 "
     "builds E_ref, E1 at every J_min candidate and the lung pairs; the sets of the later components (E2, E4, the "
     "matched sets, decoys and direction controls) are built with those components.",
     "enforcement by code only: the modules read stored one-gene and design quantities and the reference list, open "
     "no count matrix and compute no statistic of two genes; every value that a key or design_edge_sets.csv prints "
     "was recomputed from the pinned inputs and found equal; no simulated number changes; written before any "
     "simulation replicate ran"),
    ("dev_c1_switch_register", "module_design",
     "sim.switch_register with sim.switch_rules (v) and sim.streams; not implemented under row proc_after_f1: "
     "input_tables and companion_tables: the content SHA-256 of a cell's records, of a companion table and of the "
     "design outputs, and the canonical CSV form (the tables are plain CSV); r_check: the refusal of a row whose "
     "replicate count, range or hash differs, or which was built on other design outputs or on another J* than that "
     "of entry 1 (an absent row is read as in row int_c1_switch_register_1); outputs: the three C1 entries are "
     "evaluated by sim/cond/rules.py and written to one file with its own columns (the clause, the counts and "
     "limits, the criterion, the pass, the value and the outcome) in place of switch_outcomes.csv of the 13 entries, "
     "without the columns 'operating characteristic, low-resolution and low-protection flags, input SHA-256', "
     "without a decision row switch.<app key>, and without --check or the comparison with the app section of "
     "PRESPECIFIED; and the resamplings that these keys leave to 'decisions switches' are made by the rule function, "
     "on the streams that the keys name, whoever calls it.",
     "enforcement by code only: the criteria, the replicate ranges read, the limits and the streams are those of the "
     "keys, so no setting changes; the operating characteristics and flags are fixed texts of the register entries "
     "and of the decision rows and are quoted from there; written before any simulation replicate ran"),
]


def rows() -> list[dict]:
    return [dict(id=i, date=DATE, status=s, item=it, note=n) for i, s, it, n in INTERPRETATIONS + DEVIATIONS]
