"""Decision-log rows of the code of component C4, written after the F1 freeze (part of module ``after_f1``).

The rows record, under the procedure of row ``proc_after_f1`` (module ``after_f1``), what the C4 code does with the
F1 keys (``PRESPECIFIED`` of ``sagmb.common``): the split rule, the design quantities of E4, the estimator, the
bootstrap, the decision, the pilot quantities, the partial family and the score C (``sagmb.assoc``), and the
simulator with its grid, generators of arms A to H, methods, replicate analysis, rules, tables and command line
(``sagmb.sim.assoc``).  Two lists of tuples ``(id, status, item, note)``:

* ``INTERPRETATIONS`` (ids ``int_c4_``): one row per choice that can change a simulated number, a table value, a
  label or what a rule reads, where a key allows more than one meaning or is silent.  The item names the key
  (``section.key``), the words that are read, the meaning that the code gives them with the module and function,
  and the alternative that was not taken; the note says what the choice can change.  Choices on one sentence are
  one row.  The settings that fix only which random draw is which (the order of the draws within a stream, the
  names of the streams that no key names) are rows ``int_c4_streams_1`` to ``int_c4_streams_3``.  Some rows state
  a consequence of a key applied as written that a reader of the tables needs (rows ``int_c4_mom_1``,
  ``int_c4_sigma_1``, ``int_c4_score_c_3`` and ``int_c4_arm_h_5``).
* ``DEVIATIONS`` (ids ``dev_c4_``): the sentences of the keys that the C4 code does not follow.  Two were decided by
  the author before any replicate (rows ``dev_c4_arm_f_error_shares`` and ``dev_c4_arm_h_truth``); the others are
  the sentences that prescribe how the process is enforced by code, which point (2) of ``proc_after_f1`` leaves
  out, grouped by key (rows ``dev_c4_timing_rule``, ``dev_c4_run_rules`` and ``dev_c4_switch_outcomes``), a table
  that is added to those of the keys (row ``dev_c4_calibration_table``), a source of E2 that does not exist (row
  ``dev_c4_e2_built``) and the parts of the keys that belong to the application stage (row ``dev_c4_not_built``).
  The replicates of the 12 arm-E cells with the bootstrap (R = 750) are those of row ``sim_cap_02``.

Choices that cannot change a number, a table or a claim (names, record and table layouts, file formats, the
organisation of the code, numerical routes that agree to rounding error) are not rows: they are documented in the
docstrings of the modules.  No row states a result of a simulation, and none states a quantity measured on a trial
dataset; the design quantities that a row states (sizes, design effects, half weights, the calibration) are those of
the real-design inputs, which read one-gene and design quantities only.  Every row is dated ``DATE`` and was
written before any replicate of the C4 simulation ran; what was run before that date (timing-only datasets and the
calibration) is stated in row ``dev_c4_run_rules``.

    python -m sagmb.decisions write after_f1
"""
from __future__ import annotations

DATE = "2026-11-28"

INTERPRETATIONS = [
    # streams: which numbers a replicate draws (sim/assoc/dgp.py, armh.py, assoc/splits.py, bootstrap.py)
    ("int_c4_streams_1", "module_design",
     "sim.assoc_grid, '.rep<iiii> for the data', with sim.streams: the data of a replicate come from the one generator "
     "of its dataset label, in an order that the keys leave open: in arms A to G the TF, target and edge components of "
     "the population values (one row for X, one for the part of Y independent of it), the donor-error components of X, "
     "those of the part of the errors of Y independent of them, then in arm B zeta and the noise of a full-data "
     "covariate that no method reads, in arm D xi (sim/assoc/dgp.py, draw); in arm H the latent base of the three "
     "properties (TF, target and edge parts, columns C, L, M) mixed by the lower Cholesky factor of the matrix with 1 "
     "on the diagonal and rho elsewhere, the directions of the state means, the part of r0 that is not G^M, the "
     "donor-state noise b (one value per edge and donor, also for a donor without a row), u and e, then the donor "
     "errors of epsilon^L, xi and epsilon^M (sim/assoc/armh.py, draw). Not taken: another order; a symmetric square "
     "root or a common factor for the correlation of the three latent Gaussians.",
     "can change which numbers a replicate draws, not their law; the rows of a replicate are the same in any order of "
     "the replicates and in any process; written before any replicate of the C4 simulation ran"),
    ("int_c4_streams_2", "module_design",
     "assoc.splits, 'Donors are taken in the order of a seeded permutation (stream assoc.split.r<rr>)', with "
     "assoc.bootstrap (1), (2) and (4) and sim.assoc_grid, '.split.r<rr> for the 50 splits, .boot.b<bbb> for bootstrap "
     "replicate bbb (donor draws, splits, pigeonhole weights)': the donors are coded in the code-point order of their "
     "ids and a split permutes the codes (one permutation from the generator of its label); a bootstrap replicate "
     "takes from its one generator, in this order, the donor draw (one call of integers(0, 20, size=20), counted per "
     "donor), one permutation of the codes of the distinct drawn donors for each of its two splits, the TF weights and "
     "the target weights (one call of integers(0, n, size=n) each, counted per unit); in arm B a split then gives the "
     "covariate noise of its half 1 and half 2, and a bootstrap replicate that of split 1 half 1, split 1 half 2, "
     "split 2 half 1 and split 2 half 2 (sagmb/assoc/splits.py, draw_order, draw_replicate; sagmb/assoc/bootstrap.py, "
     "pigeonhole; sim/assoc/dgp.py, covariate_noise). Not taken: the natural order of the ids; multinomial calls; a "
     "permutation of all 20 donors with the absent ones passed over.",
     "can change which donors share a half in a given split and which weights a bootstrap replicate has, not their "
     "law; written before any replicate of the C4 simulation ran"),
    ("int_c4_streams_3", "module_design",
     "sim.assoc_methods, N3, 'the SD of z* over B = 200 TF x target multinomial reweightings', with sim.streams and "
     "assoc.kappa_se_rule: the 200 reweightings of N3 come from the generator of <dataset>.N3, all TF weights first "
     "(one call of integers(0, n_T, size=(200, n_T)), counted per reweighting) and then all target weights; the "
     "resamples of entry 12 take one generator per unit, switch.assoc_kappa_se.<unit>.mcboot, the unit of an arm-H "
     "pair being <cell id>:CL or <cell id>:LM and that of a level pool pool=<method>,level=<level>; the operating "
     "characteristic of entry 10 draws from switch.assoc_reliability_floor.oc.mcboot, and those of entries 11 and 13, "
     "whose streams no key names, from switch.assoc_m_pi_min.oc.mcboot and switch.assoc_partial_testable.oc.mcboot "
     "(sim/assoc/methods.py, draw_pigeonhole; sim/assoc/design.py, kappa_mcboot_label; sim/assoc/rules.py). Not taken: "
     "multinomial calls; streams of other names.",
     "can change the realised N3 standard errors, a limit of entry 12 in its last digits and the printed operating "
     "characteristics, not their law, and no value of a rule beyond its resampling error; written before any replicate "
     "of the C4 simulation ran"),
    # the split rule (sagmb/assoc/splits.py)
    ("int_c4_splits_1", "module_design",
     "assoc.splits, 'D = sum_k |N_k(half 1) - N_k(half 2)| / N_k. Here k runs over the analysis states and the states "
     "of the primary lineages': the imbalance has 15 terms, one per analysis state (10) and one per state of each "
     "primary lineage (2 and 3); a state in both lists (B cell, plasma cell, classical monocyte, macrophage) enters "
     "twice, each time with its own counts; a tie is an exact equality of the two imbalances in rational arithmetic, "
     "which the compiled rule hands to an exact reference whenever the floating-point difference is within rounding "
     "(sagmb/assoc/splits.py, split_reference, split_batch). Not taken: one term per distinct state name; a "
     "floating-point tolerance as the tie rule.",
     "can change which donors share a half in every split, hence the half weights on which sigma is calibrated; exact "
     "ties other than at the first donor do not occur in the 50 application splits; written before any replicate of "
     "the C4 simulation ran"),
    ("int_c4_splits_2", "module_design",
     "assoc.splits, 'N_k = the in-cap QC cells of state k over all donors', with '(design_blocks.csv for the analysis "
     "states; for the lineage states, the lineage cells within leadlag.lineage_tissue_rule recorded by the pseudotime "
     "stage)': an analysis term counts the in-cap cells of the eligible, regime-eligible immune 3' blocks of the donor "
     "and state; a lineage term counts the rows of the lineage's pinned cell table per donor and state "
     "(sagmb/assoc/design.py). Not taken: lineage counts restricted to in-cap cells.",
     "can change the splits and their half weights; written before any replicate of the C4 simulation ran"),
    ("int_c4_splits_3", "module_design",
     "assoc.splits, 'the same rule runs on the distinct drawn donors, with N_k multiplied by each donor's multiplicity "
     "and the closing size counted in draws. All copies of a donor go to one half', with 'Ties go to the half with "
     "fewer donors, then to half 1': with n draws the closing size is ceil(n / 2); a half can take a donor of "
     "multiplicity m when its draws plus m do not pass the closing size; a donor goes to the one half that can take "
     "it, and when both or neither can, to the half with the smaller resulting imbalance, a tie to the half with fewer "
     "draws, then to half 1; the N_k of a replicate is the sum of m_j N_jk over its drawn donors, and a state without "
     "a cell among them leaves the imbalance; the half weight of a bootstrap half is sum m_j w_j over its donors "
     "divided by that sum over both halves (sagmb/assoc/splits.py, split_batch, half_weights). Not taken: the half "
     "with fewer draws whenever neither half can take the donor, without the imbalance; an overshoot whenever the "
     "imbalance prefers it; the full-data N_k as the denominator.",
     "can change the splits of every bootstrap replicate (the case in which neither half can take a donor is frequent "
     "with copies), hence every rel*, r^x* and rhohat*; without copies the rule is that of the key; written before any "
     "replicate of the C4 simulation ran"),
    # the structure (sagmb/assoc/design.py, sim/assoc/inputs.py)
    ("int_c4_structure_1", "module_design",
     "sim.assoc_structure, 'log mean and detection over the immune analysis cells of TF and target', with 'the "
     "CollecTRI TF out-degree and target in-degree over E_ref': the log mean is the mean over the in-cap analysis "
     "cells of log1p of the counts per 10,000 and the detection the share of those cells with a count, both from the "
     "pinned per-gene table of the dataset; the two degrees are counted over all immune E_ref pairs, not within E4 "
     "(sagmb/assoc/design.py; sim/assoc/inputs.py). Not taken: the log of the mean count; degrees within E4.",
     "can change the six design covariates, hence the residualisation of the partial family, and through Z_e the "
     "nuisance and the error scale of arm B; written before any replicate of the C4 simulation ran"),
    ("int_c4_structure_2", "module_design",
     "sim.assoc_structure, 'Z_e = the E4-standardised sum of the standardised log means of TF and target': the "
     "standardisations run over the edges of the structure, every edge counting once (a TF once per edge), with the "
     "divisor n, and each structure (J) is standardised on its own edges (sim/assoc/inputs.py). Not taken: "
     "standardising the log means over the genes, each TF once; the divisor n - 1.",
     "can change Z_e materially against the per-gene reading (Z_e enters Q and g_e of arm B), and in its fourth digit "
     "at most for the divisor; written before any replicate of the C4 simulation ran"),
    # the estimator (sagmb/assoc/estimator.py)
    ("int_c4_estimator_1", "module_design",
     "assoc.estimator, 'Cross-fitted r^x_XY,r = [corr(X^(1), Y^(2)) + corr(X^(2), Y^(1))] / 2 over the edges with both "
     "scores', with 'The mean share of E4 edges missing per property and split is reported, and a property missing for "
     "more than 10% of E4 is flagged': every correlation is taken over the edges where its own two columns are defined "
     "(a reliability over the edges with both halves, each cross term over its two columns); the rank-inverse-normal "
     "transform of a column runs over the edges where that column is defined and is not repeated on the smaller set of "
     "a correlation; an edge is missing in a split when either half lacks the score, and the flag is the mean share "
     "over the splits above 10%, strictly, in exact arithmetic (sagmb/assoc/estimator.py, split_quantities, rin, "
     "missing_share). Not taken: one common edge set per split for the four correlations; the mean of the two halves' "
     "shares; a flag on any single split.",
     "can change the estimates and the reported missing share where a score is missing in some half (C in arm H, the "
     "application); arms A to G have no missing score; written before any replicate of the C4 simulation ran"),
    ("int_c4_estimator_2", "module_design",
     "assoc.estimator, 'thresholds from each half's prevalence' and 'p = the prevalence of m in that half', with "
     "assoc.bootstrap (5), 'the w_e-weighted Pearson, tetrachoric and biserial correlations': a prevalence is that of "
     "the edges that the correlation uses, under its weights: the tetrachoric thresholds come from the two margins of "
     "the weighted 2 x 2 table over the edges where both halves are defined, and the biserial factor from the weighted "
     "share of m = 1 over the edges where X and m are defined, m being the half that enters the term "
     "(sagmb/assoc/estimator.py, tetrachoric_table, biserial). Not taken: the unweighted prevalence of the half over "
     "every edge where m is defined, also inside a weighted bootstrap replicate.",
     "can change every rel*_M and biserial r^x* of a bootstrap replicate of arm E, hence the intervals of P-latent, "
     "and the point estimate where a score is missing; written before any replicate of the C4 simulation ran"),
    ("int_c4_estimator_3", "module_design",
     "assoc.estimator, 'A split in which a half has m prevalence 0 or 1 contributes no M quantity': r^x_r is not "
     "defined when either of its two terms is not, so such a split gives neither the tetrachoric reliability nor the "
     "cross-fitted correlation, while the reliability of the continuous property of that split is kept; each average "
     "on the z scale runs over the splits where its quantity is defined, and the counts are recorded "
     "(sagmb/assoc/estimator.py, evaluate_block). Not taken: r^x_r from the one term that is defined; the whole split "
     "left out of every quantity.",
     "can change rel^_X, rel^_M and rhohat in replicates with such a split (a low prevalence in arm E, or a bootstrap "
     "replicate whose weights leave no m = 1), where rel^_X then averages over more splits than rel^_M; written before "
     "any replicate of the C4 simulation ran"),
    ("int_c4_psplit_1", "module_design",
     "sim.assoc_methods, 'P-split: the per-split ratio averaged on z (point only)': the ratio r^x_r / sqrt(rel_X,r "
     "rel_Y,r) of every split with both per-split reliabilities positive, averaged as tanh of the mean of its "
     "fisher_z, so that a ratio beyond +-0.999 enters at the clip of common.fisher_z; a split with a reliability <= 0 "
     "is left out and counted, a split with an undefined quantity is left out and not counted "
     "(sagmb/assoc/estimator.py, p_split). Not taken: counting the undefined splits with the non-positive ones.",
     "defines the comparator's number; at low reliability many per-split ratios sit at the clip; no rule reads "
     "P-split; written before any replicate of the C4 simulation ran"),
    ("int_c4_mom_1", "module_design",
     "assoc.sensitivities, 'v^X_e = mean_r (X^(1)_e,r - X^(2)_e,r)^2 / 4', with sim.assoc_methods, MoM: the "
     "covariances and variances take the divisor n - 1; the mean over r of an edge runs over the splits where its "
     "differences are defined; the estimate is not clipped, its z is fisher_z with the clip 0.999 and the flag clipped "
     "is set when |rhohat| > 0.999 (sagmb/assoc/estimator.py, method_of_moments; sim/assoc/methods.py, mom). Applied "
     "as written, the division by 4 matches the full-data error variance only for equal halves: under the unequal "
     "halves of the split rule the expected v^X_e is the full-data error variance times mean_r 1 / (4 W_1r W_2r), "
     "which is 1.09 on the 50 application splits, so the correction overshoots most at low reliability. Not taken: the "
     "divisor n; a clip of the estimate at 0.999; the divisor 4 W_1r W_2r.",
     "can change the MoM rows of arm A: the over-correction raises the MoM estimate at low reliability, which is "
     "stated with the arm-A results; MoM is a comparator that no rule reads; the divisor moves the moments by the "
     "factor 1 - 1/n; written before any replicate of the C4 simulation ran"),
    # decision and pilot quantities (sagmb/assoc/decision.py, gate.py)
    ("int_c4_decision_1", "module_design",
     "assoc.decision, 'p_E <= alpha exactly when the (1 - 2 alpha) interval lies inside (-a, a), and p_A <= alpha "
     "exactly when the (1 - alpha) interval excludes 0', with assoc.bootstrap, 'SE^boot = (z*_(0.95) - z*_(0.05)) / (2 "
     "x 1.645)': a claim is p <= its level (alpha, alpha / 3 or a Holm level), the ranks k = floor(alpha (B' + 1)) and "
     "k' = floor(alpha (B' + 1) / 2) taken in integer arithmetic; covered means that the closed 95% order-statistic "
     "interval contains atanh(truth); SE^boot is the difference of the two order statistics of the 90% interval, k = "
     "floor(0.05 (B' + 1)), divided by 2 x 1.645 as printed; a rank of 0 gives no limit and no claim "
     "(sagmb/assoc/decision.py, summarise, se_boot). Not taken: strict inequalities; the open interval; the quantile "
     "Phi^-1(0.95) in place of 1.645.",
     "can change a claim or a coverage only at an exact tie of a p-value with its level or of a limit with the truth, "
     "and SE^boot, which enters v of entry 12, by the factor 1.64485 / 1.645 against the quantile; written before any "
     "replicate of the C4 simulation ran"),
    ("int_c4_decision_2", "module_design",
     "assoc.decision, 'the Clopper-Pearson 95% interval of the deciding tail count (out of B') is converted to a "
     "p-value range. A decision that would change within that range is labelled Monte Carlo-unstable': the deciding "
     "count is min(b_-, b_+) for the association test and the larger tail count for the TOST; with [l, u] its interval "
     "as a share of B', the range is [l, u] for the TOST and [min(1, 2 l), min(1, 2 u)] for the association test, the "
     "p-value that unlimited bootstrap replicates would give; the pair's p-value is set to each end, the other pairs "
     "keep theirs, Holm is applied again, and the pair is 'Monte Carlo-unstable' when one of its two decisions differs "
     "between the ends (sagmb/assoc/decision.py, p_range, family_outcomes). Not taken: the counts B' l and B' u in the "
     "finite formulas (1 + c) / (B' + 1); the Holm multipliers of the observed ranks; moving every pair at once.",
     "no simulated number (Holm and the families are not simulated); it decides the stability label of the outcome "
     "rows of the application, where the finite formulas would leave no association claim at the first Holm step of "
     "three pairs stable at B' = 500; written before any replicate of the C4 simulation ran"),
    ("int_c4_gate_1", "module_design",
     "assoc.gate, 'per pair, n_XY = the E4 edges with both scores in the average split' and 'Each is averaged over the "
     "two halves and the 50 splits', with 'with negative values set to 0': in split r the pair's edges are those with "
     "X and Y defined in both halves; n, P_T and P_G are counted on them and averaged over the splits, and deff^ takes "
     "the ratio of the split means; each of the 100 values of an icc is computed on those edges, the half-score "
     "centred there and s_x^2 with the divisor n, set to 0 when negative and then averaged; an icc without two edges "
     "that share a node is 0, and one without variation is left out of the mean (sagmb/assoc/gate.py, pilot_pair). Not "
     "taken: each icc on the property's own edges of the half; the mean of the ratios P_T,r / n_r; the floor at 0 "
     "applied to the mean.",
     "can change deff^ and SE^0, hence u and v of entry 12 and kappa: through the edges where scores are missing (C in "
     "arm H), and in every arm through the floor of each value, which raises the mean icc of a property whose node "
     "share is near 0; written before any replicate of the C4 simulation ran"),
    ("int_c4_gate_2", "module_design",
     "assoc.gate, 'z_q = Phi^-1(1 - alpha/3) = 2.128' and 'MDE = tanh(3.24 SE_z), with 3.24 = Phi^-1(1 - alpha/6) + "
     "Phi^-1(0.80)': the normal quantiles of the projected power, of the MDE and of the needed n are computed "
     "(2.128045, 3.235601 and 0.674490) and used unrounded, so that the needed n is exactly the n at which the "
     "projected power is 0.5 (sagmb/assoc/gate.py, z_q, z_mde, tost_power, needed_n). Not taken: the printed constants "
     "2.128, 3.24 and 0.674.",
     "can change the projected TOST power that the tables print next to the realised one in about its fifth decimal, "
     "and the MDE and the needed n of the application slightly; no rule reads them; written before any replicate of "
     "the C4 simulation ran"),
    # the partial family (sagmb/assoc/partial.py)
    ("int_c4_partial_1", "module_design",
     "assoc.partial, 'natural cubic splines with df = 3 of the half-specific covariates Z_e^(h). Interior knots are at "
     "the E4 tertiles; a covariate with fewer than 3 distinct values at the knots enters linearly': the basis of R's "
     "ns(x, df = 3): boundary knots at the minimum and the maximum, interior knots at the two tertiles (linear "
     "quantile rule), three columns next to the intercept; with three distinct values among the four knots the natural "
     "spline of those three (two columns), with two the linear term, and a constant covariate adds no column "
     "(sagmb/assoc/partial.py, spline_basis). Not taken: three unconstrained cubic-regression columns with one "
     "interior knot at the median; a linear term whenever two knots coincide.",
     "can change the residuals and so every P-partial number of arm B and the input of entry 13; among the design "
     "covariates only the two degrees are integer-valued and can have tied knots; written before any replicate of the "
     "C4 simulation ran"),
    ("int_c4_partial_2", "module_design",
     "assoc.partial, 'residualised by OLS (w_e-weighted in bootstrap replicates)', with assoc.bootstrap (5), 'computes "
     "the RIN unweighted over E4 per property and half': the knots of a covariate are the unweighted tertiles and "
     "extremes of its values over all edges, in a bootstrap replicate too, those of a half-specific covariate from "
     "that half's column; the weights enter the least-squares fit only, an edge of weight 0 keeps the residual y_e - "
     "x_e' b, so that the transform that follows runs over every edge, and an edge without a score stays missing "
     "(sagmb/assoc/partial.py, residualise_block). Not taken: weighted tertiles; knots over the edges in the fit only; "
     "no residual for an edge of weight 0.",
     "can change the residualised scores of every bootstrap replicate of P-partial-half, hence its intervals and entry "
     "13; written before any replicate of the C4 simulation ran"),
    ("int_c4_partial_3", "module_design",
     "sim.assoc_methods, 'the bootstrap only for P-partial-half', with assoc.partial, 'w_e-weighted in bootstrap "
     "replicates': in arm B one bootstrap run serves P and P-partial-half, on the same donor draws, splits, pigeonhole "
     "weights and covariate noise; the half-scores of a bootstrap replicate are residualised with that replicate's "
     "edge weights, transformed without weights and evaluated with the same weights (sim/assoc/replicate.py; "
     "sagmb/assoc/partial.py, residualise_block). Not taken: a second bootstrap run for the partial form, on other "
     "draws.",
     "can change the realised intervals of P-partial-half, not their law, and makes the intervals of P and "
     "P-partial-half of a replicate share their draws; written before any replicate of the C4 simulation ran"),
    # the score C (sagmb/assoc/score_c.py)
    ("int_c4_score_c_1", "module_design",
     "sim.assoc_dgp, arm H, 'The weights are 1/(v + tau^2) with the true tau^2 and v, and V_e is the model covariance "
     "from the true variance components (CR2 is not run in the simulation)', with assoc.score_c: tau^2 = var(b) + "
     "var(u) = 0.01 lambda, the variance of a donor-state value about its state mean beyond v; V_e is the covariance "
     "of the weighted state means under the whole generating model, in which b is one effect per donor and edge shared "
     "by the donor's states: Cov(mu_k, mu_k') = var(b) sum_j m_j^2 w_jk w_jk' / (W_k W_k') over the donors with a row "
     "in both states, and the diagonal adds sum_j m_j^2 w_jk^2 (var(u) + v_jk) / W_k^2; with it C is unbiased for the "
     "between-state variance of the true means of the entering states (sagmb/assoc/score_c.py, model_scores). Not "
     "taken: the diagonal covariance of the working model of cond.stage2, without the shared donor effect; tau^2 = "
     "var(u) alone.",
     "can change every half-score of C in arm H, hence lambda, rel^_C and the estimates of the pair (C, L); the "
     "working-model covariance would bias C downwards; written before any replicate of the C4 simulation ran"),
    ("int_c4_score_c_2", "module_design",
     "assoc.score_c, 'In a bootstrap replicate, all copies of a donor form one cluster. Its rows enter tau^2 and the "
     "bread with weight m_j (its multiplicity), and its cluster score is multiplied by m_j', with sim.assoc_dgp, 'with "
     "multiplicity weights in bootstrap replicates': in the model form of arm H a state mean takes the weights m_j "
     "w_jk and its covariance carries m_j^2, since the copies of a donor are the same numbers (the counterpart of a "
     "cluster score multiplied by m_j) (sagmb/assoc/score_c.py, model_scores). Not taken: m_j in the covariance, as if "
     "each copy were an independent donor.",
     "can change every bootstrap half-score of C in arm H, hence rel*_C and the intervals of (C, L); copies taken as "
     "independent donors would bias C upwards; written before any replicate of the C4 simulation ran"),
    ("int_c4_score_c_3", "module_design",
     "assoc.score_c, 'A state enters the half's fit when >= 2 distinct donors of the half have a unit of k eligible "
     "for e' and 'C_e^(h) needs K >= 2; otherwise it is missing': the copies of a donor count once; K is the number of "
     "states that enter the half, so a half in which an eligible state stays out scores the corrected between-state "
     "variance of the remaining states, whose expectation is the between-state variance of their true means and not "
     "T^C_e, which is defined on all K_e states of the edge (sagmb/assoc/score_c.py, n_entering, model_scores). Not "
     "taken: counting draws instead of distinct donors; a missing score whenever an eligible state stays out.",
     "can change the share of missing C half-scores and the scores of edges with a state left out, mostly in bootstrap "
     "halves with few distinct donors; the text is followed, and the estimand of such a half is stated here; written "
     "before any replicate of the C4 simulation ran"),
    ("int_c4_score_c_4", "module_design",
     "assoc.score_c, 'The model is fitted to the rows (j, k) of the half's donors', with its moment tau^2 and weights "
     "w_jk = 1/(v_jk + tau^2): in the application form without copies the moment tau^2 is estimated by the stage-2 fit "
     "on exactly the rows of the half's donors in the entering states, and the full-data C of an edge is the same fit "
     "on all donors (sagmb/assoc/score_c.py, fit_half, score_half, score_half_many). Not taken: the tau^2 of the "
     "full-data fit reused in both halves.",
     "can change every C half-score of the application; the simulation never calls the application form; written "
     "before any replicate of the C4 simulation ran"),
    ("int_c4_score_c_5", "module_design",
     "assoc.score_c, unit test (i), 'under the C1 population model with donor effects shared across states and moment "
     "tau^2, its relative bias is reported with its Monte Carlo interval': the C1 population model is read at the "
     "level of donor-state values, zeta_jk = mu_k + b_j + u_jk + e_jk with var(b) = var(u) = tau^2 / 2 as "
     "sim.cond_generator splits tau^2, normal values and the moment tau^2, on 20 datasets of 300 edges with 2 to 6 "
     "states and 20 donors (a half of 10), not the cell-level simulator of C1; the first part, with the working model "
     "correct and tau^2 at its true value, asserts agreement within three Monte Carlo SE (the tests of "
     "sagmb/assoc/score_c.py). Not taken: the cell-level simulator and the unit statistics of C1.",
     "can change only the relative bias that the test prints and that the supplement may report, not a simulated "
     "number; written before any replicate of the C4 simulation ran"),
    ("int_c4_kernels_1", "module_design",
     "sim.assoc_dgp, arm H, 'C^(h)_e is computed by the formula of assoc.score_c on the half's donors', with the speed "
     "of a replicate: the compiled kernels of C and of L and M may reorder and fuse the terms of their sums (vector "
     "code); a result is the same from run to run and for any number of threads on one machine, and on another "
     "processor or compiler version it can differ in its last digits (sagmb/assoc/score_c.py; sim/assoc/armh.py). Not "
     "taken: strict left-to-right sums, which take about twice the time of C.",
     "can change the last digits of an arm-H half-score on another machine only, a rank, or a sign of L, only within "
     "rounding of a tie; no table value at its printed precision; written before any replicate of the C4 simulation "
     "ran"),
    # the bootstrap (sagmb/assoc/bootstrap.py, sim/assoc/methods.py)
    ("int_c4_bootstrap_1", "module_design",
     "assoc.bootstrap, 'the mean rel* of each property next to rel^ (the attenuation of the bootstrap reliabilities)', "
     "with sim.assoc_metrics, 'the mean rel* against rel^': a record row holds the mean of rel* over the replicates of "
     "the intervals (rel_star_x, rel_star_y) and over all B replicates in which rel* is defined (rel_star_x_all, "
     "rel_star_y_all); the tables print the second, with the mean per replicate of rel* - rel^ "
     "(sagmb/assoc/bootstrap.py, mean_relstar; sim/assoc/tables.py). Not taken: the mean over the kept replicates in "
     "the tables, which conditions on rel* > 0; the mean on the z scale.",
     "can change the printed mean rel* in the cells of low reliability, where the mean over the kept replicates is "
     "larger; the law of all replicates is the one that the model of assoc.kappa_se_rule assumes; written before any "
     "replicate of the C4 simulation ran"),
    ("int_c4_bootstrap_2", "module_design",
     "assoc.bootstrap, 'a replicate with rel*_X <= 0 or rel*_Y <= 0', 'n_relstar_any = the replicates with rel*_X <= 0 "
     "or rel*_Y <= 0': an undefined rel* is not <= 0; a replicate without a rhohat* for another reason (no split of "
     "the replicate gave the quantity) is left out of the intervals too and counted apart, not in n_relstar_any, so it "
     "does not weigh on the bound of 25; a bootstrap half without a donor is not a failure: its scores are missing and "
     "the estimator leaves that split out of the replicate; B' is the number of replicates with a rhohat* "
     "(sim/assoc/methods.py, boot; sagmb/assoc/bootstrap.py, exclusions; a test holds the two equal). Not taken: an "
     "undefined rel* counted as not positive; a replicate with an empty half drawn again.",
     "can change n_relstar_any, B' and whether a pair is assessable only in a replicate in which both splits leave a "
     "quantity undefined (a 0/1 half of weighted prevalence 0 or 1, or every draw on one donor), which the design "
     "sizes make rare; written before any replicate of the C4 simulation ran"),
    ("int_c4_bootstrap_3", "module_design",
     "assoc.bootstrap (4), 'TF weights w_a ~ Multinomial(n_T4; uniform) over the TFs of E4 and target weights w_c ~ "
     "Multinomial(n_G4; uniform) over its targets', with 'where n_T4 and n_G4 are the TF and target counts of E4 at "
     "J_min': the number of draws is the number of units of the edge set that is evaluated, so that the replicates of "
     "an arm-G cell draw the n_T and n_G of its own structure (sagmb/assoc/bootstrap.py, pigeonhole, draw_replicate). "
     "Not taken: the counts of the main structure in arm G while the units are those of the structure at J.",
     "can change the law of the pigeonhole weights of arm G only, whose total is the number of its own units; written "
     "before any replicate of the C4 simulation ran"),
    ("int_c4_bootstrap_4", "module_design",
     "assoc.bootstrap, 'The same replicates evaluated with w_e = 1 give the donor-only intervals': every draw of a "
     "replicate is made as before, the TF and target weights included, and the estimator and the residualisation of "
     "the partial family run without weights (sagmb/assoc/bootstrap.py, run with unit weights). Not taken: pigeonhole "
     "weights in the residualisation and unit weights in the correlations only.",
     "no simulated number, the donor-only form being an application sensitivity; it defines that sensitivity for the "
     "partial family; written before any replicate of the C4 simulation ran"),
    # the generator of arms A to G (sim/assoc/dgp.py)
    ("int_c4_sigma_1", "module_design",
     "sim.assoc_dgp, 'corr_r = V_X / sqrt((V_X + sigma_X^2 g2 / W_1r)(V_X + sigma_X^2 g2 / W_2r)), with V_X = var(T^X "
     "+ delta Q)' and 'In arm B, sigma_X is calibrated with V_X = var(T^X)': V = 1, the model variance of the "
     "population values and not their variance over the edges of a replicate, in every arm and on every structure; the "
     "formula sets sigma in arm D too, where the error shared by every half then raises the split-half reliability of "
     "Y above its level (an expected reliability of about 0.65 at the level 0.50), and in arm E rel_Y is the "
     "reliability of the latent Y (sim/assoc/dgp.py, prepare, calibrate_sigma). Not taken: the variance realised over "
     "E4; a calibration of arm D that includes the shared error.",
     "can change every half-score if read otherwise; in arm D rel^_Y lies above the design level by construction, "
     "which a reader of the arm-D rows needs; written before any replicate of the C4 simulation ran"),
    ("int_c4_sigma_2", "module_design",
     "sim.assoc_dgp, 'sigma_X is found by bisection to a tolerance of 1e-4 in rel': the bisection runs on [0, s], s = "
     "sqrt(V (1 - rel) / (2 rel)), the solution at W_h = 1/2 and an upper bound for any split, and returns s when its "
     "reliability is within 1e-4 and otherwise the first midpoint within 1e-4 (sim/assoc/dgp.py, calibrate_sigma). Not "
     "taken: the root to machine precision; another bracket.",
     "can change sigma in its fourth digit and every simulated score with it; no table value beyond its last digits "
     "and no claim; written before any replicate of the C4 simulation ran"),
    ("int_c4_sigma_3", "module_design",
     "sim.assoc_dgp, sigma_X 'averaged on the Fisher-z scale over the cell's 50 splits (the assoc.splits rule on the "
     "donors and weights of sim.assoc_structure)', with sim.assoc_grid, '.split.r<rr> for the 50 splits': sigma is "
     "calibrated once per cell on the 50 application splits of assoc.splits (streams assoc.split.r<rr>), while each "
     "replicate draws its own 50 splits from its own split streams by the same rule (sim/assoc/dgp.py, prepare; "
     "sim/assoc/replicate.py, analyse). Not taken: sigma calibrated again on each replicate's own splits.",
     "would make sigma vary by replicate if read otherwise; at the calibrated sigma the expected reliability over a "
     "replicate's own splits stays within about 0.003 of the level (a design computation over random splits of the "
     "real counts); written before any replicate of the C4 simulation ran"),
    ("int_c4_errors_1", "module_design",
     "sim.assoc_dgp, the donor errors, 'The components are standard normal and independent across donors, nodes and "
     "edges': in arms A to G every donor has an error for every edge, whatever the eligibility of its states; these "
     "arms read neither the eligible states nor n_jk, which only arm H reads (sim/assoc/dgp.py, draw). Not taken: "
     "errors only from the donors with an eligible unit of the edge.",
     "can change every half-score of arms A to G if read otherwise; the key states no such restriction outside arm H; "
     "written before any replicate of the C4 simulation ran"),
    ("int_c4_threshold_1", "module_design",
     "sim.assoc_dgp, arm E, 'c_h = sqrt(V_Y + sigma_Y^2 / W_h) Phi^-1(1 - pi) for prevalence pi in half h', with "
     "'Bootstrap copies reuse the same eta_ej': for a half with copies the threshold takes the variance factor v_h = "
     "sum_j m_j^2 w_j / (sum_j m_j w_j)^2 of its error mean in place of 1 / W_h, so that every half, a bootstrap half "
     "included, has the prevalence pi; the full data has its own threshold at v = 1; the 0/1 property is 1{observed "
     "score > 0}, and P-RIN ranks the observed score (sim/assoc/dgp.py, half_design, thresholds, half_scores). Not "
     "taken: 1 / W_h with W_h the half's share of the replicate's weighted cells, under which a bootstrap half misses "
     "the prevalence.",
     "can change the bootstrap halves of arm E, hence rel*_M, the intervals of P-latent and the inputs of entries 11 "
     "and 12; written before any replicate of the C4 simulation ran"),
    ("int_c4_covariate_1", "module_design",
     "sim.assoc_dgp, arm B, 'nu^(h) = 0.3 e^X + 0.3 e^Y + sqrt(0.82) n^(h), where e are the standardised half errors "
     "and n is standard normal': e = epsilon(h) / sqrt(v_h), of unit variance in every half, a half with copies "
     "included, without the error scale g_e; e^X and e^Y are the errors of X and of Y of the same half; nu has unit "
     "variance because omega = 0 in arm B (sim/assoc/dgp.py, half_scores). Not taken: standardising sigma g_e epsilon, "
     "the error as it enters the score.",
     "can change the observed covariate G^(h) of arm B, hence P-partial-half, P-partial-full and entry 13; written "
     "before any replicate of the C4 simulation ran"),
    ("int_c4_nuisance_1", "module_design",
     "sim.assoc_dgp, arm B, 'Q_e = 0.5 Z_e + sqrt(0.75) zeta_e (zeta with shares 0.2/0.1/0.7), delta = 0.3, and g_e = "
     "exp(-Z_e/2) / sqrt(mean_e exp(-Z_e))': one Q per replicate enters X and Y alike, as the truth rho_marg requires; "
     "g_e multiplies the errors of X and of Y; the mean over the edges of the structure gives mean_e g_e^2 = 1 "
     "exactly, so the calibration takes g2 = 1; zeta and the shared error xi of arm D keep the printed shares 0.2 / "
     "0.1 / 0.7 (sim/assoc/dgp.py, draw). Not taken: g_e on X only.",
     "can change the half-scores of arm B if read otherwise; written before any replicate of the C4 simulation ran"),
    ("int_c4_truths_1", "module_design",
     "sim.assoc_metrics, 'bias against the method's truth: rho_marg for marginal methods, rho for the partial and "
     "latent ones, the Monte Carlo RIN truth in arm H. N1-N3 are compared with rho_marg': the truths of arms A to G "
     "are the model values, rho_marg = (rho + delta^2) / (1 + delta^2) and rho of sim.assoc_dgp, not the correlations "
     "realised over the edges of a replicate; rho for P-latent, P-partial-half and P-partial-full, rho_marg for N1 to "
     "N3, P, P-split, P-pig50, P-RIN and MoM (the two differ in arm B only); covered and the claims of a row use the "
     "same truth (sim/assoc/dgp.py, truths; sim/assoc/replicate.py, method_truths). Not taken: the correlation of the "
     "population values realised in each replicate.",
     "can change bias, coverage and claims if read otherwise; written before any replicate of the C4 simulation ran"),
    # arm H (sim/assoc/armh.py)
    ("int_c4_arm_h_1", "module_design",
     "sim.assoc_dgp, arm H, 'zeta_jke = mu_ek + b_ej + u_ejk + e_jke for the donors with an eligible unit of k for e, "
     "with var(b) = var(u) = 0.005 lambda and var(e_jke) = lambda / max(n_jk - 3, 1)', with sim.assoc_structure, 'the "
     "donor-state in-cap cell counts n_jk (design_blocks.csv)': n_jk is the number of in-cap cells of the eligible 3' "
     "blocks of donor j in state k, the same for every edge; b is one value per edge and donor, shared by the donor's "
     "states; b, u and e are independent across donors, states and edges; a_e is a standard normal vector over the K_e "
     "states eligible for the edge at the structure's J, centred and scaled so that (K_e - 1)^-1 sum_k a_ek^2 = 1 "
     "(sim/assoc/armh.py, layout, draw). Not taken: counts per edge from the edge's own passing blocks; b drawn per "
     "donor and state.",
     "can change every C half-score of arm H, its calibrated lambda and rel^_C; written before any replicate of the C4 "
     "simulation ran"),
    ("int_c4_arm_h_2", "module_design",
     "sim.assoc_dgp, arm H, 'xi^(h) and epsilon^L(h) are donor-level errors built like epsilon (unit variance at W_h = "
     "1/2)': each is the weighted donor mean of its own donor errors (shares 0.2 / 0.1 / 0.7, divided by sqrt(w_j)) "
     "divided by sqrt(2), so that its variance is 1 / (2 W_h) without copies, 1 at W_h = 1/2 and 1/2 for the full "
     "data; the two errors and epsilon^M are independent of each other (sim/assoc/armh.py, errors, half_scores). Not "
     "taken: each half standardised to variance 1 whatever its weight; donor errors shared by xi and epsilon^L.",
     "can change every L half-score, sigma_L and rel^_L, and with them the signs of L that drive the bias of the pair "
     "(L, M) (row dev_c4_arm_h_truth); written before any replicate of the C4 simulation ran"),
    ("int_c4_arm_h_3", "module_design",
     "sim.assoc_dgp, arm H, 'Each is found by bisection to a tolerance of 0.001, on calibration replicates common to "
     "every bisection step, so that the mean split-half reliability of each RIN half-score over the 50 splits equals "
     "the level's rel': the search runs on the variance scale (lambda, sigma_M^2, sigma_L^2) from the starts 2 (1 - "
     "rel) / rel, (1 - rel) / (2 rel) and 0.015 (1 - rel) / rel, doubles or halves until the target is bracketed, "
     "bisects the bracket on the log scale and ends at the first value whose mean reliability is within 0.001; the "
     "target is the plain mean over the calibration replicates of the estimator's own split-averaged rel^; the base "
     "draws are kept and rescaled at every step; a target that cannot be reached (a reliability at scale 0 already "
     "below it) returns 0 marked as not reached, and nothing else is tuned (sim/assoc/armh.py, solve, calibrate). Not "
     "taken: a bisection on the arithmetic scale; a tolerance on the bracket width; iterating to the root; an error, "
     "or a changed constant, for a target out of reach.",
     "can change lambda, sigma_M and sigma_L within the band of the tolerance (about 0.5% of a variance scale), hence "
     "every arm-H half-score slightly; every target is reached on the real structure; written before any replicate of "
     "the C4 simulation ran"),
    ("int_c4_arm_h_4", "module_design",
     "sim.assoc_dgp, arm H, 'on 200 calibration replicates drawn at rho = 0 (stream sim.assoc.H.calib.rel=<rel>); "
     "sigma_L is set per cell, on 100 calibration replicates (stream sim.assoc.H.calib.rho=<rho>,rel=<rel>)': one "
     "generator per stream, a calibration replicate being one full draw of a replicate from it, the replicates one "
     "after the other; lambda and sigma_M of a level use the same 200 replicates; their half-scores are taken on the "
     "50 application splits, not on splits drawn per replicate (sim/assoc/armh.py, calibrate). Not taken: a generator "
     "per calibration replicate; draws of only the property calibrated; fresh splits per replicate.",
     "can change the calibrated values within their Monte Carlo error, the SE of a mean rel^ over 100 to 200 "
     "replicates; written before any replicate of the C4 simulation ran"),
    ("int_c4_arm_h_5", "module_design",
     "sim.assoc_dgp, arm H, 'Truths: the correlations of the RIN of the population values, (T^C, T^L) and (T^L, T^M) "
     "over E4, by Monte Carlo over 100 draws of the population values (stream sim.assoc.H.truth)': one generator; per "
     "draw the latent base and nothing else, every rho applied to the same base; per draw the Pearson correlation of "
     "the rank-inverse-normal values with average ranks; the truth is the plain mean of the 100 correlations, also at "
     "rho = 0, where it is a Monte Carlo value close to 0 and not 0; the truth of (C, L) at rho = 0.2 lies below 0.2, "
     "since T^C = 0.01 Q_K(Phi(G^C)) depends on K and the pooled ranks of T^C are not a monotone function of G^C "
     "(sim/assoc/armh.py, truths). Not taken: the z-average of the correlations; one large draw; 0 at rho = 0 by "
     "definition.",
     "can change the truth column, bias, coverage and the equivalence claims of the four arm-H cells; written before "
     "any replicate of the C4 simulation ran"),
    # methods and status (sim/assoc/design.py, methods.py, replicate.py)
    ("int_c4_methods_arm_h", "module_design",
     "sim.assoc_methods, 'Arm H runs N1, P and P-pig50 for the pairs (C, L) and (L, M).', against 'point methods in "
     "every cell' of the same key and 'Point methods run in every replicate of every cell' of sim.assoc_grid: the "
     "arm-H sentence is the list of the arm's methods, so that N2, N3 and P-split are not run in arm H, and the two "
     "general sentences say that the point methods of a cell run in each of its replicates and the bootstrap in the "
     "boot cells only (sim/assoc/design.py, methods). Not taken: N1, N2, N3, P, P-split and P-pig50 for each arm-H "
     "pair.",
     "can change a table: the rows N2, N3 and P-split of arm H are absent; no number of another row, no rule input and "
     "no quantity of the summary table changes, and the rows could be added later without running the bootstrap again; "
     "written before any replicate of the C4 simulation ran"),
    ("int_c4_n3_1", "module_design",
     "sim.assoc_methods, 'N3: TOST and 95% interval on the same z with the pigeonhole SE: the SD of z* over B = 200 TF "
     "x target multinomial reweightings of the RIN full-data scores, with no donor resampling, cross-fit or "
     "disattenuation': z is that of N1, fisher_z of the Spearman correlation of the full-data scores; z*_b is fisher_z "
     "of the weighted Pearson correlation of the rank-inverse-normal full-data scores, transformed once without "
     "weights; the SE is the SD of the z* with the divisor B_kept - 1, an undefined z* being left out "
     "(sim/assoc/methods.py, n3). Not taken: an interval centred at the Pearson correlation of the RIN scores; the "
     "divisor B.",
     "can change the centre of the N3 interval against the alternative (the Spearman correlation of normal scores is "
     "about 0.955 of the Pearson correlation at small values) and its SE by sqrt(199 / 200) against the divisor B; "
     "written before any replicate of the C4 simulation ran"),
    ("int_c4_naive_1", "module_design",
     "sim.assoc_methods, N1, 'p = 2 Phi(-|z| / sqrt(1.06 / (n - 3)))', and N2, 'TOST on the same z with SE = sqrt(1.06 "
     "/ (n - 3)) (90% interval inside +-atanh(Delta))': every claim of N1 to N3 is a p-value compared with its level "
     "(the association claim p <= 0.05, orthogonal its complement; the TOST p-value max(Phi((z - a) / SE), Phi(-(z + "
     "a) / SE)) at alpha and at alpha / 3); the limits stored take the printed constants 1.96 and 1.645, and covered "
     "is |z - atanh(truth)| <= 1.96 SE (sim/assoc/methods.py, n1_n2, n3). Not taken: exact quantiles in the limits and "
     "in covered.",
     "can change a coverage against a claim only for a z within 2e-5 SE of a limit, so no rate in practice; written "
     "before any replicate of the C4 simulation ran"),
    ("int_c4_status_1", "module_design",
     "sim.assoc_metrics, 'the failure reason: no finite rhohat, failed tetrachoric or biserial fit, failed split': a "
     "point estimate is 'failed tetrachoric or biserial fit' when a fit of one of its splits did not converge, else "
     "'no finite rhohat' when rel^_X, rel^_Y or r^x is undefined, else 'ok', also with a reliability <= 0 (then "
     "without rhohat, z^ and SE^0); P-split, N1 to N3 and MoM are 'no finite rhohat' without their statistic, P-pig50 "
     "takes the status of P, and the bootstrap never changes a status; a method, or a step it rests on, that raises a "
     "numerical error gives 'failed: <ErrorName>'; every row of a replicate is 'failed split' when a half of one of "
     "its 50 splits has no donor with cells; a failed point part marks the estimator, P-split and P-pig50, a failed "
     "bootstrap run every bootstrapped row and P-pig50 (sim/assoc/methods.py; sim/assoc/replicate.py, analyse). Not "
     "taken: a reliability <= 0 as a failure; an undefined reliability as 'ok'; 'no finite rhohat' for a raised error.",
     "can change the failure share and the events of the rules, for which every status other than 'ok' is an event; a "
     "raised error, an undefined reliability and an empty half are not expected at the design sizes; written before "
     "any replicate of the C4 simulation ran"),
    ("int_c4_grid_class", "module_design",
     "sim.assoc_grid, 'every boot cell of arms A, B, E, F, G and H is class D', 'the point-only cells and the arm-C "
     "cells are class P', with sim.replicate_policy, the wording of a label by the class of its row: the class belongs "
     "to the cell, and every method row of a class-D cell, N1 to N3 included, takes the wording of class D, so that "
     "'calibrated' can be printed for them (sim/assoc/design.py; sim/assoc/tables.py). Not taken: class P for the "
     "comparator rows of a class-D cell, which no rule reads.",
     "can change the words of a label in the metrics table, no number; written before any replicate of the C4 "
     "simulation ran"),
    # the rules of entries 10 to 13 (sim/assoc/design.py, rules.py)
    ("int_c4_rules_pools", "module_design",
     "assoc.reliability_floor_rule, 'A pool without arm-H units takes the Clopper-Pearson limit. In a pool with arm-H "
     "units', 'the pool takes the Korn-Graubard limit', with shared.mc_interval: whether a pool holds arm-H units is "
     "decided by its units by design, not by the replicates that turn out assessable; in a Korn-Graubard pool an arm-H "
     "replicate is one cluster of its assessable pairs and every other replicate a cluster of size 1; a pool without "
     "an assessable replicate has the upper limit 1 and fails, and a Korn-Graubard pool with fewer than 2 clusters has "
     "no interval and does not license (sim/assoc/design.py, floor_pools; sim/assoc/rules.py, judge). Not taken: the "
     "limit chosen by the realised content of a pool; the two pairs as independent replicates.",
     "can change the limit of a pool whose arm-H units have no assessable replicate (Korn-Graubard over clusters of "
     "size 1 is slightly wider) and the limits of the pools with arm H against independent pairs; written before any "
     "replicate of the C4 simulation ran"),
    ("int_c4_rules_units", "module_design",
     "assoc.reliability_floor_rule, '(i) pooled: the non-coverage pooled over every unit', with the veto (v): every "
     "one of the 39 units enters pool (i) and the veto at every candidate, the units of a level below the candidate "
     "included, with their replicates assessable at the candidate; (ii) is arm A at level <= r, (iii) arms F and H at "
     "the lowest level >= r (0.25 for r <= 0.25, 0.50 at 0.50, none at 0.80), (iv) the rho = 0.2 units of level >= "
     "max(r, 0.50) (sim/assoc/design.py, floor_pools). Not taken: the units below the candidate left out of (i) and of "
     "the veto.",
     "can change the pooled counts of criterion (i) and which units can veto at a candidate; the key and the design "
     "model of the register agree with the reading; written before any replicate of the C4 simulation ran"),
    ("int_c4_rules_events", "module_design",
     "assoc.reliability_floor_rule, 'Assessable replicate at r: both split-averaged rel^ >= r and n_relstar_any <= "
     "25', with sim.switch_rules (ii), a failure 'counts as an event': a row with a missing rel^ is not assessable; a "
     "row whose exclusion count is missing (a bootstrap run that failed) is assessable when its status is not 'ok', so "
     "that the failure is read as an event; an assessable 'ok' row without the value of a decision (no interval) is an "
     "event and is listed; n_events leaves the failures out, and a rule reads x = n_events + n_failed "
     "(sim/assoc/rules.py, assessable, realised). Not taken: a row without the count never assessable; an undecided "
     "row left out of n.",
     "can change the counts of a rule in the protective direction, one event more per such row; no such row is "
     "expected; written before any replicate of the C4 simulation ran"),
    ("int_c4_rules_unevaluable", "module_design",
     "sim.switch_register, 'an app key that reads the outcome of an earlier entry (order_and_dependencies) is "
     "evaluated at the value written there', with the protected values of the four C4 rules: an app key whose value is "
     "computed from the protected value of an unevaluable earlier entry is 'unevaluable' too, with its own protected "
     "value and the reason: entries 11 and 13 and app.assoc_kappa_se read the floor of entry 10, app.assoc_kappa_se_m "
     "also the prevalence of entry 11; an app key is unevaluable when a unit or cell that it reads has no row in the "
     "companion table (sim/assoc/rules.py, evaluate, inherit). Not taken: a later entry written as 'evaluated' at the "
     "protected value of an earlier one.",
     "can change the outcome words of entries 11 to 13 in the outcome file when an earlier entry is unevaluable, not a "
     "value, the protected value of each being the one computed at the protected floor; written before any replicate "
     "of the C4 simulation ran"),
    ("int_c4_rules_oc", "module_design",
     "assoc.reliability_floor_rule, 'the operating characteristic recomputed at the realised assessable counts', with "
     "sim.replicate_policy (D), which defines an operating characteristic by a nominal part and a protection part: the "
     "realised assessable flags are kept and only the events are drawn, 2,000 times in blocks of at most 500; only the "
     "nominal part is recomputed: for entry 10, P(each candidate passes) and the law of the floor with a non-coverage "
     "of 0.05 in every unit and a claim rate of 0.05 in the rho = 0.2 units of level >= 0.50 and 0 below (the nominal "
     "case of the register), the two pairs of an arm-H replicate and the two decisions of a replicate drawn "
     "independently; for entries 11 and 13 the same kind of figure, with a claim rate of 0.05 in every rho = 0.2 unit "
     "at the floor; the protection figures (one unit, arm or level at 1.5 times nominal) are not recomputed, and those "
     "printed are the figures that the register states at the counts of the design (sim/assoc/rules.py, "
     "floor_oc_passes, floor_law, event_draws). Not taken: the protection scenarios drawn at the realised counts; a "
     "claim rate of 0.05 in every rho = 0.2 unit of entry 10.",
     "can change the printed operating characteristics only, not the value of a rule; the structure as built is larger "
     "than the sizes that the register assumed, so the protection figures are printed as design values; written before "
     "any replicate of the C4 simulation ran"),
    ("int_c4_rules_expected", "module_design",
     "assoc.kappa_se_rule, 'E_c = R_c s_c, computed by 'decisions switches' from design quantities only, never from a "
     "realised count', with its units that enter at E_c >= 50: E_c comes from the design model of the register at the "
     "sizes of the structures as built (|E4(J)|, P_T and P_G of the committed structure table): n_eff = n / deff of "
     "the main structure at the shares (0.2, 0.1), arm F at its own design effect, arm G with its own n / deff over "
     "that of the main structure, arm E at R = 750 (row sim_cap_02); each E_c and each pool sum is rounded half up to "
     "six decimals from its shortest decimal form, and a level pool holds every cell of its level (sim/assoc/rules.py, "
     "expected_count, kappa_units; sim/c4_model.py). Not taken: the sizes that the register assumed.",
     "can change which cells enter entry 12 alone and which level pools form, and so the value of app.assoc_kappa_se; "
     "on the sizes as built every cell enters alone; written before any replicate of the C4 simulation ran"),
    ("int_c4_rules_kappa", "module_design",
     "assoc.kappa_se_rule, 'kappa_unit = the 97.5% percentile of ratio recomputed in 2,000 resamples of the unit's "
     "assessable replicates (in a pool stratified by cell, the two pairs of an arm-H replicate resampled together)': "
     "the values are the assessable 'ok' replicates with finite u = z^ / SE^0 and v = SE^boot / SE^0; per cell of the "
     "unit, in the order of the design, one call integers(0, k, size=(2000, k)) over its k replicates with a value; a "
     "drawn arm-H replicate brings the values of both pairs; SD with the divisor n - 1, RMS(v) = sqrt(mean v^2), "
     "numpy's default (linear) quantile; a unit with fewer than 2 values does not enter; the value is the largest "
     "limit rounded up to two decimals from its shortest decimal form (sim/assoc/rules.py, kappa_values, strata, "
     "kappa_limit, round_up). Not taken: resample by resample across the cells of a pool; another quantile rule.",
     "can change the Monte Carlo value of a limit in its last digits and, at a boundary of the rounding, kappa by "
     "0.01; written before any replicate of the C4 simulation ran"),
    ("int_c4_rules_power", "module_design",
     "assoc.kappa_se_rule, 'In every rho = 0 bootstrap cell, the realised TOST power', 'is reported next to the power "
     "projected with the calibrated factor', with sim.assoc_metrics, 'Realised against projected TOST power at rho = "
     "0': every bootstrapped method of a rho = 0 boot cell is reported (P, and P-partial-half too in arm B; P-latent "
     "in arm E), each at the thresholds of the entry that reads it; the realised power is the rate of the equivalence "
     "claim at level alpha / 3 over the replicates assessable at the floor, n being those replicates and a failure no "
     "claim, in the outcome file and in the metrics table alike; the projected power is the mean over the assessable "
     "'ok' replicates of the power at kappa x SE^0 with each replicate's own SE^0 (kappa as written, "
     "app.assoc_kappa_se_m for P-latent) in the outcome file, and at the factor 1 in the metrics table "
     "(sim/assoc/rules.py, kappa_se; sim/assoc/tables.py). Not taken: the projection at the mean or the median SE^0; "
     "the failures left out of n.",
     "can change the two printed power figures, not a value of a rule; the power is not linear in SE^0, so the mean of "
     "the projections differs from the projection at the mean; written before any replicate of the C4 simulation ran"),
    # the summary tables (sim/assoc/tables.py)
    ("int_c4_tables_failures", "module_design",
     "shared.mc_interval, 'n counts the replicates', 'in which the method returned a decision', with "
     "sim.assoc_metrics, 'and the failure share': in the metrics table a row whose status is not 'ok' enters no mean "
     "and no rate, the realised TOST power excepted, and is counted in n_failed; the failure share is one row per "
     "method over all its rows, and the failures among the assessable rows of a candidate are in n_failed of its rows "
     "(sim/assoc/tables.py, method_rows). Not taken: failures counted as events in the metrics table, as the rules "
     "count them; a failure share per candidate.",
     "can change every rate of a group with a failure; the counts of the rules are in the switch-input table; written "
     "before any replicate of the C4 simulation ran"),
    ("int_c4_tables_undecided", "module_design",
     "shared.mc_interval, 'untestable replicates and method failures (failed fit, non-finite statistic) are counted "
     "and reported next to the rate; an untestable replicate never enters n, and a method failure is never counted as "
     "a non-event', with sim.switch_rules (ii): an 'ok' row without a value of its decision (an interval that could "
     "not be formed, B' < 39, or an N3 row without a standard error) is counted in n_no_decision of every rate row of "
     "the metrics table; in a rate over all rows it is left out of n, and in a rate among the rows assessable at a "
     "candidate it is in n and is an event, as the rules count it, so that such a rate and the count of the rule agree "
     "on the same rows (sim/assoc/tables.py, rate_columns). Not taken: such a row left out of n everywhere, as an "
     "untestable replicate.",
     "can change a rate among the assessable rows where such a row exists, which the design sizes make rare; written "
     "before any replicate of the C4 simulation ran"),
    ("int_c4_tables_labels", "module_design",
     "sim.assoc_metrics, 'Rates with nominal level 0.05 (association at rho = 0, non-coverage, equivalence at rho = "
     "Delta) also carry their shared.bradley_rule category': non-coverage carries a label for every method with an "
     "interval; a claim rate carries one when the truth of the row is the cell's rho by design, so not for the "
     "marginal methods of arm B, whose truth is rho_marg; the arm-H cells at rho = 0 and 0.2 count as cells at rho, "
     "their truths being Monte Carlo values close to it (sim/assoc/tables.py, decisions_of). Not taken: a label "
     "decided by the row's numeric truth.",
     "can change which rows carry a label; written before any replicate of the C4 simulation ran"),
    ("int_c4_tables_intervals", "module_design",
     "shared.mc_interval, with sim.assoc_metrics, 'RMSE and SD of z^' and 'Ratios of replicate quantities carry the "
     "replicate-bootstrap percentile interval of shared.mc_interval': the RMSE of z^ (against atanh of the row's "
     "truth) carries the roots of the limits of the mean squared error, the SD of z^ (divisor n - 1) no interval, the "
     "RMS of SE^boot the roots of the mean-square interval, and the ratio RMS(SE) / SD(z^) the replicate-bootstrap "
     "interval on the stream of the cell, sim.assoc.<cell id>.mcboot, drawn afresh for every method and pair of the "
     "cell, the replicates in increasing order (sim/assoc/tables.py). Not taken: an interval for the SD; a replicate "
     "bootstrap for the RMS; one stream per method.",
     "can change the printed limits of these rows, not their points; written before any replicate of the C4 simulation "
     "ran"),
    ("int_c4_tables_pools", "module_design",
     "sim.assoc_metrics, 'for every cell and pool of assoc.kappa_se_rule, the design-expected and realised assessable "
     "counts, the ratio and kappa', with the P-latent cells of assoc.kappa_se_rule at pi >= app.assoc_m_pi_min: the "
     "metrics table has these rows at every candidate up to the design level of the cell, and a row for every level "
     "pool that the rule would form at the candidate, with the pool label as cell id, the summed E_c, the summed "
     "assessable count and the ratio over the values of all its cells; it is written before the rules, so its P-latent "
     "cells and pools are those of every prevalence (pi >= 0.05), while the outcome file prints the set at the "
     "realised prevalence (sim/assoc/tables.py, method_rows, pool_rows). Not taken: rows per candidate prevalence.",
     "can change the members, hence E_c and the ratio, of a P-latent pool when the realised prevalence is above 0.05; "
     "on the sizes as built no pool forms; written before any replicate of the C4 simulation ran"),
    ("int_c4_tables_assessable", "module_design",
     "sim.assoc_metrics, 'P's not-assessable shares at each floor candidate, by reason (a split-averaged rel^ below "
     "the candidate; n_relstar_any above 25), and the failure share': the shares are over all rows of the method; a "
     "missing rel^ counts under the reliability reason, the count reason is n_relstar_any > 25 alone, and a row can "
     "have both; the same for P-latent and P-partial-half at their thresholds (sim/assoc/tables.py, method_rows). Not "
     "taken: a third reason for a missing rel^.",
     "can change the share of the reliability reason when a rel^ is missing; written before any replicate of the C4 "
     "simulation ran"),
    ("int_c4_summary_1", "module_design",
     "sim.assoc_metrics, the quantities 'orth_rate' (N1's rate in its cell) and 'claim_band_eq_rate' of "
     "sim_assoc_summary.csv: orth_rate is taken over the 'ok' N1 rows of the cell with a decision, without a label; "
     "claim_band_eq_rate is the pooled equivalence-claim rate of criterion (iv) of assoc.reliability_floor_rule as the "
     "rule reads it (failures as events; Korn-Graubard where arm H is pooled), with its label in the wording of class "
     "D, 'not resolved at R = <R>' below 1,000 replicates, and no value at n = 0 (sim/assoc/tables.py, orth_rows, "
     "claim_band_rows; sim/assoc/rules.py, claim_band). Not taken: a failure as no orthogonal call in orth_rate; the "
     "wording of class P.",
     "can change n and the rate of orth_rate when N1 fails, and the words of the label of claim_band_eq_rate; written "
     "before any replicate of the C4 simulation ran"),
    ("int_c4_summary_claim_band", "module_design",
     "shared.mc_interval, for a rate pooled over several tests of one replicate, 'the design effect N / n_eff and the "
     "replicate-bootstrap percentile interval (2,000 resamples of the replicates or draws, stream <cell or placebo "
     "label>.mcboot) are reported next to it', with sim.assoc_metrics, whose summary table has 'the columns quantity, "
     "candidate, cell (the cell id, or the cell at which a maximum is attained), n, x, value, lo, hi, label and "
     "status': the quantity claim_band_eq_rate keeps these columns; the design effect and the effective size of its "
     "Korn-Graubard pool are printed in the outcome file of entry 10, in the row of criterion (iv) at each candidate, "
     "and no replicate-bootstrap interval is computed for this pool, which spans cells (sim/assoc/tables.py, "
     "claim_band_rows; sim/assoc/rules.py). Not taken: summary columns added for the design effect, a bootstrap "
     "stratified by cell and the probability of 'calibrated' at n_eff.",
     "can change what is printed next to the pooled claim-band rate, not its value, its limits or its label; written "
     "before any replicate of the C4 simulation ran"),
    ("int_c4_summary_2", "module_design",
     "sim.assoc_metrics, 'quantity 'bias_max_hi', one row per candidate r: the largest |mean(rhohat) - rho| + 1.96 MC "
     "SE over the boot cells of arms A and F', with its design-expected count and its tie rule: the cells read are the "
     "boot cells of arms A and F at any rho with a design level >= r and a rounded E_c >= 50; the value of a cell is "
     "taken over its P rows assessable at r with status 'ok' and a finite rhohat (SD with the divisor n - 1), a cell "
     "with fewer than 2 values has none, and a tie goes to the first cell id in code-point order (sim/assoc/tables.py, "
     "bias_rows, bias_hi). Not taken: the first cell in the order of the grid.",
     "can change the cell named at an exact tie (for example the pair (0.8, 0.8) against (0.1, 0.8)) and n; written "
     "before any replicate of the C4 simulation ran"),
]

DEVIATIONS = [
    ("dev_c4_arm_f_error_shares", "author_decision",
     "sim.assoc_dgp, 'The donor errors are eta^X_ej = (sqrt(0.2) a^X_{a j} + sqrt(0.1) b^X_{c j} + sqrt(0.7) g^X_{e "
     "j}) / sqrt(w_j)', printed with the shares 0.2 / 0.1 / 0.7 in every arm, while arm F sets the shares of the "
     "population values to 0.4 / 0.2 / 0.4: in arm F the donor errors carry the arm's shares 0.4 / 0.2 / 0.4, as the "
     "population values do, so that the half-scores have the arm's node shares at every reliability; every other arm "
     "keeps the printed shares (sim/assoc/dgp.py, draw). Reason: the design effect that assoc.kappa_se_rule gives the "
     "arm-F cells (about 27 against about 7 on the main structure) assumes the arm's node shares in the half-scores; "
     "with the printed shares the noisy half-scores of arm F would keep node shares close to those of the main arm.",
     "author 2026-11-27, asked before any replicate; changes the node sharing of the errors of arm F, hence the spread "
     "of its estimates and the kappa of its cells; the results state it with the arm-F rows; written before any "
     "replicate of the C4 simulation ran"),
    ("dev_c4_arm_h_truth", "author_decision",
     "sim.assoc_dgp, arm H, 'L^(h)_e = sign(r0_e + 0.05 xi^(h)_e) (sign(r0_e) T^L_e + sigma_L epsilon^L(h)_e)' with "
     "'r0_e = 0.1 + 0.1 (0.5 G^M_e + sqrt(0.75) z_e), with z_e standard normal, so it is correlated 0.5 with T^M', and "
     "the truth sentence 'Truths: the correlations of the RIN of the population values, (T^C, T^L) and (T^L, T^M)': "
     "every row and rule of arm H is judged against the frozen truth of the key, the pair (L, M) included, and no "
     "second truth is computed. The sign errors of L depend on |r0_e|, which the key correlates with T^M, so the "
     "expected half-score of L, (1 - 2 p_e) T^L_e with p_e the probability of a sign error, carries an association "
     "with M that the correlation of the population values does not have; P then estimates the association of the "
     "half-scores and not the frozen truth of (L, M), and the bias is reported as what arm H shows (assoc.estimand: "
     "arms E and H measure the bias of the estimator when the errors of the half-scores are not additive and "
     "independent).",
     "author 2026-11-28, on a finding of the independent review of the C4 code, asked before any replicate: 'Keep "
     "frozen truth'; no code changes; the (L, M) rows of the four arm-H cells (bias, non-coverage, claim rates) and "
     "the units of the rules that hold them are read against the frozen truth, and the results state the bias with "
     "them; written before any replicate of the C4 simulation ran"),
    ("dev_c4_timing_rule", "module_design",
     "sim.assoc_grid, the timing rule, '5 timing-only datasets of the arm-A boot cell', 'are timed, and the projection "
     "is recomputed with the measured t_split and |E4(J*)|. The projection and the timing are a decision-log row', and "
     "the cut order, 'if the projection exceeds 44.7 CPU-h', 'the arm-C bootstrap is cut (point estimates only) by a "
     "dated decision-log row', with sim.cut_order and sim.budget; not implemented under row proc_after_f1: no timing "
     "probe with a decision-log row, no comparison with 44.7 CPU-h and no cut; every cell runs at the R of "
     "sim.assoc_grid, the 12 arm-E boot cells at R = 750 by row sim_cap_02. The cost is measured, not projected: wall "
     "times of timing-only datasets (streams sim.assoc.<cell id>.timing<r>, never a replicate stream) and of a trial "
     "run of the first replicates in a scratch folder, and a command that sums the wall seconds stored with the "
     "replicates and the seconds of the calibration in process-hours, with a projection for the replicates still to "
     "run; nothing is compared or decided by code; the projection formula of the key is a function of the design "
     "module (sim/assoc/design.py, cost_breakdown).",
     "enforcement by code: every R is that of the key or of row sim_cap_02, so no simulated number or table changes; "
     "one process-hour is 3,600 wall seconds of one process whatever its threads; a cut or a reduction would be an "
     "author's decision and a dated decision of module after_f1; written before any replicate of the C4 simulation "
     "ran"),
    ("dev_c4_run_rules", "module_design",
     "sim.run_rules, with the process clauses of sim.assoc_structure, assoc.order_of_operations and sim.design_inputs; "
     "not implemented under row proc_after_f1: (i) the tables command refuses an incomplete run by writing nothing "
     "while a cell is short of its R; with an option it writes the tables of the complete cells and withholds the "
     "outcomes of the rules; a selection of cells writes its tables into a folder of its own and no rule file; the "
     "rules refuse a companion table that does not hold every cell with the bootstrap at its R; (ii) no content "
     "SHA-256 of the records or of the tables (the tables are plain CSV), and the timing file of a cell is written "
     "beside its records by the tables command; (iv) no freeze_guard('F1'); no stage meta and its hashes, no "
     "recomputation of J* by the switch function of cond.j_min_rule, no comparison with a stage meta and none of the "
     "refusals of freeze_F2: J* is read from the committed outcome table of the first component (entry 1 of "
     "sim_cond_switch_outcomes.csv, J* = 5), and the main structure is E4 at J = 5; the membership lists of "
     "design_sets are read as files, without the pin table, and the pinned one-gene and design files through the "
     "reader of the pinning stage; the design values derived from them are written to the committed table "
     "sim_assoc_structure.csv, without source or SHA-256 columns; (v) before the run, timing-only datasets on the real "
     "structure gave wall times, row counts and the status column, and the calibration ran on the real structure; a "
     "trial run of the first replicates of some cells, in a scratch folder to try the commands, uses their replicate "
     "streams: of it only the lines that the commands print are read, its records stay unread in that folder, which is "
     "removed, and the run draws the same datasets again.",
     "enforcement by code, no statistic: no simulated number, table value or rule changes; that no summary table is "
     "read before the run is complete rests on the order in which the commands are given, while the outcomes of the "
     "rules are held back by the commands; wall times of replicates are seen before the run is complete, and the "
     "manuscript states that enforcement by code stopped at F1; written before any replicate of the C4 simulation ran"),
    ("dev_c4_switch_outcomes", "module_design",
     "sim.switch_register (entries 10 to 13, their input and companion tables, the outputs) with sim.switch_rules (v), "
     "sim.assoc_metrics, ''decisions switches' recomputes every assessable flag, count and limit', and "
     "assoc.order_of_operations (4); not implemented under row proc_after_f1: the four rules are evaluated by the "
     "rules module of the simulation (sim/assoc/rules.py), called by the tables command and by a command of its own, "
     "on the companion table sim_assoc_replicates.csv, in the order of the register, each at the values that the "
     "earlier ones gave, and written to sim_assoc_switch_outcomes.csv, not by 'decisions switches' and not as "
     "decision-log rows; that file has columns of its own (the counts, the rates without failures, the effective size "
     "and design effect of a Korn-Graubard pool, the reason of an unevaluable outcome) and no SHA-256 and no check "
     "mode; the integer-count table sim_assoc_switch_inputs.csv is written from the companion table; kappa and the "
     "power projected with the calibrated factor are printed in the outcome file, not in the metrics table where "
     "sim.assoc_metrics lists kappa.",
     "enforcement by code only: the criteria, the replicates read and the limits are those of the keys, so no setting "
     "changes; the outcomes are those of the companion table as last written, which the rules accept only when it "
     "holds every cell with the bootstrap at its R; written before any replicate of the C4 simulation ran"),
    ("dev_c4_calibration_table", "module_design",
     "sim.assoc_metrics, the summary tables of the C4 simulation, with the companion and input tables of "
     "sim.switch_register, and sim.design_inputs, 'the simulation stage records the value it derives from the pinned "
     "input in its calibration table': the tables command writes a fifth table, sim_assoc_calibration.csv, a copy of "
     "the calibration that the calibration command stores with the outputs: the calibrated sigma of every cell of arms "
     "A to G with the expected reliability it achieves on the application splits, lambda and sigma_M of each level and "
     "sigma_L of each cell of arm H with the reliability achieved, the last bracket and the number of steps, and the "
     "four arm-H truths with their Monte Carlo SE; the design values derived from the pinned inputs are in "
     "sim_assoc_structure.csv (row dev_c4_run_rules).",
     "an addition: no table that a key names changes; the calibrated values are design quantities, computed before any "
     "replicate; written before any replicate of the C4 simulation ran"),
    ("dev_c4_e2_built", "module_design",
     "assoc.e4, 'from the E1 and E2 membership lists of stage design_sets', with assoc.order_of_operations (2): the "
     "stored membership list of design_sets holds no E2 (its lineage column is empty), so the design module builds E2 "
     "of each primary lineage from the same one-gene indicators: the E_ref pairs of the stored list whose two genes "
     "pass leadlag.evaluability_screen on the lineage's pinned per-gene temporal table (detection >= 0.10 by the "
     "integer rule of the pseudotime stage, R2_t >= 0.01, a gene without a row not passing); E1(J) is recomputed from "
     "the passing blocks of the stored edge-states and must equal the E1 rows of the list (sagmb/assoc/design.py).",
     "departs from the source that the key names, not from the sets: E2 is the set that the rule defines, its sizes "
     "equal J_L of the committed lead-lag design table, and no two-gene quantity is read; written before any replicate "
     "of the C4 simulation ran"),
    ("dev_c4_not_built", "module_design",
     "assoc.splits, assoc.score_c, assoc.score_l, assoc.score_m, assoc.controls, assoc.sensitivities, assoc.partial, "
     "assoc.gate, assoc.decision and assoc.order_of_operations (2) and (5) to (8): the parts that belong to the "
     "application stage are not built in this component, and nothing of them is simulated: the half-scores of L (a "
     "pseudotime per half) and of M (half networks) on real data; the C score on a cond.stage2 fit with donor copies "
     "(rows entering tau^2 and the bread with their multiplicity, the cluster score multiplied by it), which needs a "
     "stage-2 fit with multiplicities, and with it unit test (ii) of assoc.score_c; the reference sets of "
     "assoc.controls; the sensitivities of assoc.sensitivities other than the method of moments; the probit residual "
     "biserial of assoc.partial; the stages assoc_gate and assoc_app (the gate row, the outcome table, the macros); "
     "the per-half pseudotimes and the lineage usability of stage assoc_design, and the E4 of the DoRothEA and TRRUST "
     "sensitivities. The library functions that the application will reuse (estimator, bootstrap, decision, gate, "
     "partial and the score C without copies) are built and tested.",
     "parts of the application that a later stage builds: no simulated number, table or rule depends on them, the "
     "simulation of arm H using the model form of C; written before any replicate of the C4 simulation ran"),
]


def rows() -> list[dict]:
    return [dict(id=i, date=DATE, status=s, item=it, note=n) for i, s, it, n in INTERPRETATIONS + DEVIATIONS]
