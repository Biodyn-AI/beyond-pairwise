"""Decision-log rows of the code of component C3, written after the F1 freeze (part of module ``after_f1``).

The rows record, under the procedure of row ``proc_after_f1`` (module ``after_f1``), what the C3 code does with the
F1 keys (``PRESPECIFIED`` of ``sagmb.common``): the networks, scores, graph nulls, data-level nulls, intervals,
labels and the closure test (``sagmb.motifs``), and the simulator with its design, real-design inputs, generator,
truths, replicate analysis, tables, rules and command line (``sagmb.sim.motifs``).  Two lists of tuples
``(id, status, item, note)``:

* ``INTERPRETATIONS`` (ids ``int_c3_``): one row per choice that can change a simulated number, a table or a claim,
  where a key allows more than one meaning or is silent.  The item names the key (``section.key``), the words that
  are read, the meaning that the code gives them and the alternative that was not taken; the note says what the
  choice can change.  The settings that fix only which random draw is which (the form of a proposal, the order of
  the draws within a stream) are one row per group of modules (rows ``int_c3_graph_nulls_5``, ``int_c3_streams_1``
  and ``int_c3_streams_3``).
* ``DEVIATIONS`` (ids ``dev_c3_``): the sentences of the keys that the C3 code does not follow.  One is a choice
  between two keys that disagree (row ``dev_c3_closure_reps``); the others are the sentences that prescribe how the
  process is enforced by code, which point (2) of ``proc_after_f1`` leaves out, grouped by key, a table that is
  added to those of the keys (row ``dev_c3_diagnostics_table``) and the writing and the form of the inputs table
  (row ``dev_c3_inputs_table``).

Choices that cannot change a number, a table or a claim (names, record and table layouts, file formats, the
organisation of the code, numerical routes that agree to rounding error) are not rows: they are documented in the
docstrings of the modules.  No row states a result of a simulation, and none states a quantity measured on a trial
dataset; the design quantities that a row states (the pooled library values, the range of the detection pools) are
those of the real-design inputs.  Every row is dated ``DATE`` and was written before any replicate of the C3
simulation ran.

    python -m sagmb.decisions write after_f1
"""
from __future__ import annotations

DATE = "2026-11-23"

INTERPRETATIONS = [
    # motifs/graph.py, motifs/scores.py: networks and scores
    ("int_c3_scores_1", "module_design",
     "motifs.scores, 'a pair without a contributing block or with W_ab < W_min = 0.25 x the median of W_ab over C "
     "has s = 0', with shared.block_gene_detection: the median runs over all pairs of C, the pairs with W_ab = 0 "
     "included, so it can be 0; a gene passes in a block when at least 5 of the block's cells are nonzero and these "
     "are at least 5% of them, as row marg_block_gene_detection reads the rule; a fold computes the eligibility, "
     "W_ab and W_min again on its own blocks; the reported number of pairs below W_min counts W_ab < W_min strictly, "
     "the pairs with W_ab = 0 among them when W_min > 0 (motifs/scores.py, s2_weights, eligible). Not taken: the "
     "median over the pairs with a contributing block, or the full-data W_min in every fold.",
     "can change which pairs have s = 0 and so the S2 network of the A1 datasets that sim.switch_register entry 8 "
     "reads, and of the application; written before any replicate of the C3 simulation ran"),
    ("int_c3_scores_2", "module_design",
     "motifs.scores, 'r_ab,b = the within-block Spearman (midranks)', with motifs.n4 (9), 'S2 recomputed with the "
     "observed per-block gene eligibility and W floor': a replicate of N4^W is scored with the eligibility, W_ab and "
     "W_min of the observed data (in a fold, of the fold's cells); where the ranks of an eligible gene do not vary "
     "in a block of the replicate (no cell, or only equal cells, above its zero block there), r_ab,b is 0 for its "
     "pairs and the block keeps its weight n_b - 3; an entry that is eligible in the observed data keeps its weight "
     "also when the replicate has fewer than 5 cells above the zero block there (motifs/scores.py, s2_from_ranks; "
     "motifs/n4w.py, replicate). Not taken: the block left out of the sum and of W_ab for that pair, or the "
     "replicate's own eligibility.",
     "can change the S2 scores of genes of low detection in the N4^W replicates, hence theta and theta^cal of S2 "
     "(the rows that sim.switch_register entry 8 reads); written before any replicate of the C3 simulation ran"),
    ("int_c3_scores_3", "module_design",
     "sim.motifs_methods, 'score variants under N3b (B = 199) on reps 0-29: factor-adjusted Spearman at k* and "
     "Ledoit-Wolf partial correlation', with motifs.scores: the Ledoit-Wolf score is the absolute partial "
     "correlation from the inverse of the Ledoit-Wolf (2004) shrinkage estimate, with the scaled-identity target, of "
     "the correlation matrix of the midranks (columns centred and scaled to variance 1 with divisor n, so the matrix "
     "that is shrunk is the Spearman matrix); a gene without variance or with fewer than 5 nonzero cells is left out "
     "of the matrix and has s = 0; the factor-adjusted score is |r^U| at the N4 fit at k* (row "
     "int_c3_closure_test_1) with the same genes unranked; both take the budget of kappa = 10, the tie keys of the "
     "dataset and N3b graphs at 100|E| attempts without the mixing rule (motifs/scores.py, lw_partial; "
     "motifs/pipeline.py, variant_tests). Not taken: shrinkage of the covariance matrix of the midranks or of the "
     "normal scores, another shrinkage intensity, or the mixing rule for the variants.",
     "can change the two variant rows of sim_motifs_size_power.csv, which no rule reads; written before any "
     "replicate of the C3 simulation ran"),
    ("int_c3_scores_4", "module_design",
     "motifs.scores, which names no precision, with motifs.n4 (2), 'float32, symmetrised': midranks are float32 "
     "(exact); each column is centred and scaled in float64 and the cross-products that give S1, the within-block "
     "correlations of S2 and R_W are taken in float32; the weighted sums of S2 and every eigen-decomposition are "
     "float64 (motifs/scores.py, corr_block; motifs/copula.py, normal_corr). Not taken: float64 throughout.",
     "can change a correlation in about the seventh decimal and so which of two almost tied pairs enters a graph at "
     "the cut; no systematic effect and no claim; written before any replicate of the C3 simulation ran"),
    ("int_c3_budget_1", "module_design",
     "motifs.budget, 'ties are broken by a uniform key per pair of C drawn once per dataset ... in the canonical "
     "pair order', with motifs.objects, 'canonical pair order: TF by Ensembl id, then partner by Ensembl id': the "
     "pairs are listed by TF and then by partner, a TF-TF pair once, under the TF with the smaller id; one uniform "
     "number per pair is drawn in that order; among pairs of equal score the pair with the larger key comes first, "
     "so a block of ties at the cut gives its places to its largest keys (motifs/graph.py, tie_keys, top_edges). Not "
     "taken: the smaller key first, or a TF-TF pair listed under both TFs.",
     "can change which of several exactly tied pairs enters a graph (the scores are float32, so exact ties at the "
     "cut can occur), no law and no claim; the application takes the same order; written before any replicate of the "
     "C3 simulation ran"),
    # motifs/swaps.py: graph nulls
    ("int_c3_graph_nulls_1", "module_design",
     "motifs.graph_nulls, 'N1 = the exact sp34 directed swap on the directed representation ..., 3|E| attempts': as "
     "in the legacy code that motifs.legacy reproduces, one attempt draws two arcs independently and uniformly from "
     "the arc list, with replacement; two equal draws are refused and count as an attempt; |E| is the number of arcs "
     "of the directed representation (two per TF-TF edge, one per TF-non-TF edge); a self-loop that a swap makes "
     "stays in the list and can move again; N1b refuses in addition a swap that would make a self-loop "
     "(motifs/swaps.py). Not taken: two distinct arcs per attempt, or |E| the number of undirected edges.",
     "can change the length of the N1 and N1b chains (longer by the share of TF-TF edges among the edges of the "
     "graph) and with it every N1 and N1b row; written before any replicate of the C3 simulation ran"),
    ("int_c3_graph_nulls_2", "module_design",
     "motifs.graph_nulls, 'statistics by the sp34 counter (FFL, feedback) and Tri of the undirected simple "
     "projection (self-loops dropped)' and 'M ... is tested only under N1 and N1b', with motifs.statistics: the M of "
     "a null graph under N1 and N1b is the feedback count of the legacy counter, (2 x the reciprocated TF pairs + "
     "the self-loops) / 2 rounded down, so under N1 a self-loop adds to it; Tri is counted on the projection in "
     "which an arc in either direction is an edge, so a null graph can hold more TF-TF edges than G_obs; the FFL "
     "count and the self-loops of the null graphs are recorded as means and not tested (motifs/swaps.py; "
     "motifs/pipeline.py, graph_tests). Not taken: the reciprocated TF pairs without self-loops as the M of an N1 "
     "graph.",
     "can change, slightly, the M tests under N1 (N1b has no self-loop), among them the N1 rows of "
     "sim_motifs_psi.csv; the number of self-loops is stored, so the other count can be formed; written before any "
     "replicate of the C3 simulation ran"),
    ("int_c3_graph_nulls_3", "module_design",
     "motifs.graph_nulls, 'mixing rule per null, dataset and score at kappa = 10' and 'in simulation the same rule "
     "runs on every dataset (S1 at kappa = 10; the first 50 of its B = 199 graphs against 50 extra graphs)': the "
     "rule runs for each of N1, N1b, N3 and N3b, for N1 and N1b from their own first length 3|E| with |E| in arcs; "
     "the statistic compared is Tri, the variances have divisor 49 and the inequality is strict; on a failure all B "
     "graphs are drawn again at the longer length on the same labels, and the 50 extra graphs serve the comparison "
     "only (motifs/swaps.py, mixing). Not taken: the rule for N3 and N3b only, or the divisor 50.",
     "can change which datasets repeat a null at a longer chain and so their graph-null rows; a mixed chain fails "
     "one comparison with a probability of about 0.003 (a difference beyond 3 standard errors), and the share of "
     "datasets with a longer chain is a row of sim_motifs_diagnostics.csv; written before any replicate of the C3 "
     "simulation ran"),
    ("int_c3_graph_nulls_4", "module_design",
     "motifs.graph_nulls, the same passages, with sim.motifs_methods, 'the mixing rule of motifs.graph_nulls on "
     "every dataset (S1, kappa = 10)', silent on the graphs that the rule does not compare: the length that the rule "
     "leaves in force for a null and score of a dataset holds for every graph of that null and score in the analysis "
     "of that dataset: the other budgets, the first 39 graphs of the comparison at equal B, the fold graphs (a fold "
     "runs no rule of its own) and the inner N3b graphs of the N4 replicates and of their folds; S2 runs its own "
     "rule, whose length holds for the S2 fold graphs and for the inner graphs of the N4^W replicates; the truth "
     "datasets, the N5 replicates and the score variants run no rule and take 100|E| (motifs/pipeline.py; "
     "sim/motifs/replicate.py). Not taken: 100|E| for every graph other than the B full-data graphs at kappa = 10.",
     "can change, in a dataset in which a null fails a comparison, the rows of that null at the first 39 graphs and, "
     "for N3b, its rows at the other budgets, theta^cal and the interval of theta^cal; nothing in a dataset in which "
     "no null fails; written before any replicate of the C3 simulation ran"),
    ("int_c3_graph_nulls_5", "module_design",
     "motifs.graph_nulls, 'N3 = undirected swaps of the simple graph ...; N3b = ... the block chosen with "
     "probability proportional to its edge count', with motifs.streams, 'numba kernels run serially with one seed "
     "per replicate or graph', both silent on how an attempt is drawn (numerical and ordering settings that fix the "
     "realised draws): N3 draws two edges uniformly with replacement and one coin that chooses between the two ways "
     "of pairing their four ends; N3b draws one edge from all edges, whose block is the block of the attempt, and "
     "the second edge from that block, with a coin in the TF-TF block only; equal draws are refused; the chains are "
     "symmetric and lazy, so their stationary law is uniform on the graphs that swaps reach from G_obs; the edge "
     "list starts in a fixed order, so a null graph depends on the graph and its label only; each chain has its own "
     "small generator, seeded from its label, whose bounded draws are exactly uniform (motifs/swaps.py). Not taken: "
     "two distinct edges per attempt, a fixed pairing without a coin (not symmetric), or the order of the caller's "
     "edge list.",
     "can change the realised null graphs and the acceptance rates, not the law of a mixed chain and no claim; "
     "written before any replicate of the C3 simulation ran"),
    # motifs/copula.py, motifs/jackknife.py, motifs/closure.py: latent correlation, intervals, closure test
    ("int_c3_n4_1", "module_design",
     "motifs.n4 (3), 'bilinear in (pi_i, pi_j) and inverted in rho by monotone linear interpolation': the curve of a "
     "pair is the bilinear interpolation, in the zero fractions themselves, of the four neighbouring curves of the "
     "table; the inverse is linear in rho between two grid values; the table is made non-decreasing in rho by a "
     "running maximum, and on a flat stretch of a curve the largest rho of the stretch is taken; an R_W below the "
     "curve gives -0.99 and one at or above its upper end 0.99 (motifs/copula.py, bridge_invert). Not taken: "
     "interpolation linear in atanh(rho) or on another scale of pi, or the smallest rho of a flat stretch.",
     "can change every entry of the latent correlation within the interpolation error of the grid; for two genes of "
     "low detection the curve is flat at its lower end, and a pair without a common expressing cell takes the lower "
     "clip -0.99 of the key; the number of entries at that clip is recorded with every fit; written before any "
     "replicate of the C3 simulation ran"),
    ("int_c3_n4_2", "module_design",
     "motifs.n4 (1) and (2), 'midranks over the C3 cells with zeros as one tie block' and 'R_W = the Pearson "
     "correlation matrix of the columns of W': every tie takes its midrank, also a tie among nonzero values; a "
     "column of W without variance (a gene that is zero or constant in every cell) gets zero correlations and a unit "
     "diagonal and is counted (motifs/copula.py, normal_scores, normal_corr). Not taken: ordinal ranks among tied "
     "nonzero values, or such a gene left out of the fit.",
     "can change the latent correlation, slightly, in a dataset with ties among nonzero values or with such a gene, "
     "whose pairs the constant-gene rule of motifs.objects leaves unranked in any case; written before any replicate "
     "of the C3 simulation ran"),
    ("int_c3_jackknife_1", "module_design",
     "motifs.jackknife, 'its loadings rotated by the orthogonal Procrustes rotation onto the full-data loadings', "
     "with motifs.n4 (4), 'the top-k eigenpairs', silent on the sign of an eigenvector: the rotation minimises the "
     "distance to the full-data loadings over all orthogonal matrices, reflections included; each eigenvector of a "
     "fit takes the sign that makes its entry of largest magnitude positive (motifs/copula.py, procrustes, "
     "top_eigenpairs). Not taken: proper rotations only, or the signs that the eigen-solver returns.",
     "can change the replicates of a fold whose best alignment is a reflection of a factor (with proper rotations "
     "only, such a fold would not share its random numbers with the full-data fit) and the realised N4 replicates of "
     "a dataset, not their law; written before any replicate of the C3 simulation ran"),
    ("int_c3_jackknife_2", "module_design",
     "motifs.jackknife, 'V_J = (D - 1)/D sum_d (theta_(-d) - theta_bar)^2', with motifs.closure_test, 'the "
     "leave-one-donor-out jackknife SE of z': theta_bar is the mean of the D fold estimates, and the SE of a closure "
     "test is centred at the mean of the fold values of z in the same way; the full-data estimate is the centre of "
     "the interval only (motifs/jackknife.py, v_jackknife; motifs/closure.py, jackknife_se). Not taken: the sum "
     "centred at the full-data estimate, which is never smaller.",
     "can change V_J of every interval and the SE of every closure test; written before any replicate of the C3 "
     "simulation ran"),
    ("int_c3_jackknife_3", "module_design",
     "motifs.jackknife, 'theta: Tri*_bd / mean over b of Tri*_bd', 's_y^2 = the variance of the null term y_b over "
     "the B_full full-data replicates' and 'c_d^2 = the variance of Tri_g / mean_g Tri_g': the null term of theta "
     "divides by the mean over the replicates at hand, the B_fold replicates of a fold and the B_full replicates of "
     "the full data; the null part of a fold estimate uses its B_fold replicates, that of theta_hat all B_full "
     "replicates; s_y^2, c_d^2 and c_0^2 are sample variances with divisor n - 1; an input that is not finite gives "
     "an interval that is not finite (motifs/jackknife.py; motifs/swaps.py, null_mean; motifs/pipeline.py, "
     "jackknife_block). Not taken: for the full data the mean over its first B_fold replicates, or the divisor n.",
     "can change the Monte Carlo terms of V by a factor (n - 1)/n (0.995 at 199 graphs or replicates, 0.95 at 20 "
     "graphs) and s_y^2 of theta slightly; no label is expected to change; written before any replicate of the C3 "
     "simulation ran"),
    ("int_c3_closure_test_1", "module_design",
     "motifs.closure_test, 'R^U = rho_tilde - Lambda Lambda' and r^U_uv = R^U_uv / sqrt(R^U_uu R^U_vv)' and 'per "
     "test z = atanh(r)': the diagonal of R^U is the uniqueness Psi of the fit, which equals 1 - ||lambda_j||^2 "
     "except for a gene at the floor 0.005 of motifs.n4 (4), so |r^U| can exceed 1 for such a gene; only the r of a "
     "test is clipped at 0.999 before atanh; a test given the third node in which 1 - (r^U_uw)^2 or 1 - (r^U_vw)^2 "
     "is not positive has no value and is a failed test; the same r^U is the factor-adjusted score of motifs.scores "
     "and the residual correlation of motifs.n4_plus_r (motifs/copula.py, resid_corr; motifs/closure.py, z_values). "
     "Not taken: the literal diagonal 1 - ||lambda_j||^2, which can be 0 or negative, or the three r^U of a test "
     "clipped before the formula.",
     "can change the tests and calls of the triangles that hold a gene at the uniqueness floor: they are failed "
     "tests here and would be extreme z values with a call under the second alternative; also the factor-adjusted "
     "score variant and the weight pool of N4+R (row int_c3_n4_plus_r_1); written before any replicate of the C3 "
     "simulation ran"),
    ("int_c3_closure_test_2", "module_design",
     "motifs.closure_test, 'its standard error the leave-one-donor-out jackknife SE of z over the folds' and 'E9 = "
     "the FFL-compatible share of the triangles of G_K', silent on a test without a value: a test fails when its z, "
     "or its z in any fold, is not finite or when its SE is exactly 0, and no fold is dropped; a triangle with a "
     "failed test has no call, neither 'FFL-compatible' nor 'closure-explained'; the FFL-compatible share E9 divides "
     "by all triangles of its group, so a triangle without a call counts as not FFL-compatible, and the number of "
     "such triangles is reported; the pooled rates of sim.motifs_metrics count, per dataset, the tests and the "
     "triangles with a decision (m_r), a failed test and a triangle without a call being counted apart; a fold fit "
     "that fails makes every test of its dataset a failed test (motifs/closure.py, evaluate, calls, shares; "
     "sim/motifs/replicate.py). Not taken: the folds without a value dropped and the SE taken over the others (as "
     "cond.unit_variance does in C1), or p_max over the tests that have a p-value.",
     "can change, where a test fails, E9 by at most the share of triangles without a call, and the closure rates of "
     "sim_motifs_closure.csv; written before any replicate of the C3 simulation ran"),
    ("int_c3_closure_test_3", "module_design",
     "motifs.closure_test, 'G = 10 seeded pseudo-donor groups of equal size (stream suffix closure_groups, "
     "sim.motifs_streams), df = 9': one permutation of the cells is drawn and the i-th cell of the permutation gets "
     "group i mod 10, the rule of row int_c1_unit_variance_2; in arms M, CLO and O1 the test has one fit per "
     "left-out group, started from the full-data Psi and rotated onto the full-data loadings; in arm A it takes the "
     "z values of the fold fits of the jackknife at k*, without a second set of fits; in arm CLO, which has no N4 "
     "replicates, the fit at k* is made for the test (motifs/closure.py, pseudo_donor_groups; motifs/pipeline.py, "
     "fold_closure; sim/motifs/replicate.py). Not taken: ten contiguous slices of the permutation, or groups "
     "stratified by cell type.",
     "can change every closure SE of arms M, CLO and O1 within its own Monte Carlo noise (which cells share a "
     "group), not its law and no claim; written before any replicate of the C3 simulation ran"),
    # motifs/n4.py, motifs/n4w.py: the data-level nulls N4 and N4^W
    ("int_c3_n4_3", "module_design",
     "motifs.n4 (5), 'zero block z*_ij <= q_j with the observed pi_j; PIT ranks: ... other cells (n + 1) "
     "Phi(z*_ij)', with motifs.jackknife, 'the full data use all rows and fold -d the rows of its cells with its own "
     "fit': a replicate of a fold takes the zero fractions of the fold's own fit and, in the PIT ranks, the number "
     "of the fold's cells as n; the constant-gene rule of a replicate reads 'fewer than 5 cells above the zero "
     "block' among the rows used (motifs/n4.py, latent_values, rank_latent). Not taken: the full-data zero fractions "
     "and the full-data n in every fold.",
     "can change every fold replicate and so every interval; no claim; written before any replicate of the C3 "
     "simulation ran"),
    ("int_c3_n4_4", "module_design",
     "motifs.n4 (6), 'PIT is used if at every such (k, kappa) the paired 95% interval ... lies inside +-delta/10 = "
     "+-0.0095', with sim.motifs_tier1, 'a failed pilot sets exact midranks for every replicate of its cell': the "
     "bound is ln(1.10)/10 = 0.009531 with its limits included, as every threshold derived from delta takes ln 1.10 "
     "itself (delta/4 = 0.023828 in motifs.b_fold_rule); sd(d) has divisor 39; a (k, kappa) with a draw in which "
     "only one count is 0 fails, and its mean and limits are reported over the other draws; a (k, kappa) whose "
     "interval is not finite fails; the pilot networks take the tie keys of the timing-only dataset; a fit of the "
     "pilot that fails numerically also sets exact midranks; the pilot fits the timing-only dataset of the cell at "
     "its own k* and, in A1 and A2, at min(2k*, 50) (motifs/n4.py, pit_pilot; sim/motifs/replicate.py, pilot). Not "
     "taken: the printed 0.0095, open limits, or a draw with one zero count taken as d = 0.",
     "can change the ranking method of a cell, and with it every N4 replicate of the cell and of its truths, only at "
     "the boundary or in a cell where a pilot network has no triangle, the fallback that sim.motifs_tier2 expects "
     "for its cell with k0 = 0 and no regulation; written before any replicate of the C3 simulation ran"),
    ("int_c3_n4_5", "module_design",
     "sim.motifs_methods, 'on A1 reps 0-39, S2 with N4^W_k* ..., with its jackknife and the labels of both "
     "statistics', with motifs.jackknife, 'S2 folds drop the donor's blocks and refit N4^W by subtracting the "
     "donor's block cross-products': S2 is analysed at kappa = 10 only; the constant-gene rule reads all cells of "
     "the dataset (of the fold in a fold, of the blocks in a replicate); every donor is a fold, also a donor without "
     "a block of 10 cells, whose fold keeps the full sums; df = floor(D_Kish) - 1 comes from the cells per donor of "
     "the whole dataset (7, as for S1); a gene whose eligible blocks all belong to the left-out donor has sums of "
     "exactly 0 in the fold, as in a direct fit on the fold's cells; the replicates take the draws of the S1 "
     "replicates with the same index and exact within-block midranks whatever the PIT pilot gave "
     "(motifs/pipeline.py, s2_block; motifs/n4w.py, drop). Not taken: S2 also at kappa = 2.5, or df from the cells "
     "that lie in blocks.",
     "can change the S2 labels of A1 replicates 0 to 39, which sim.switch_register entry 8 reads; written before any "
     "replicate of the C3 simulation ran"),
    ("int_c3_estimands_1", "module_design",
     "motifs.estimands, 'expectations are replicate means', silent on a count of 0: theta, theta^M and theta^+R take "
     "the logarithm of the replicate mean, so a replicate without a triangle is an ordinary value; theta^cal takes "
     "the mean of the logarithms of the replicates' ratios, so one replicate with Tri* = 0, or with an inner N3b "
     "mean of 0, leaves the estimate without a finite value, which is a failure and is counted (motifs/n4.py, theta, "
     "theta_cal, theta_m). Not taken: such replicates left out of the mean of logarithms, or a constant added to the "
     "counts.",
     "can change the failure counts of theta^cal where triangles are few (the cells with k0 = 0 and no regulation; "
     "kappa = 2.5 in arm A, where one replicate of 39 without a triangle makes theta^cal of its dataset a failure "
     "while theta stays finite); the number of replicates with a zero count is a column of the records; written "
     "before any replicate of the C3 simulation ran"),
    ("int_c3_streams_1", "module_design",
     "motifs.streams, 'N4 replicates motifs.n4.<dataset>.k<kk>.rep<bbbb> (F_b and E_b over all C3 rows; folds use "
     "their rows; N4^W uses the same draws ...)' and the labels of N4+R, silent on the order of the draws within a "
     "label (numerical and ordering settings that fix the realised draws): one generator per label; N4 draws F and "
     "then E, in float32; an N4^W replicate reads row i of that draw for cell i, so a cell has the same draws under "
     "S1 and S2, and the inner graphs of an S2 replicate take the labels of the S1 replicate with the same index; "
     "for N4+R the TF order is one permutation; a replicate seeds its swap chain from its graph label, draws one "
     "place of the weight pool per arc on its weights label and F and then the residual normals on its latent label; "
     "a pilot draws these parts in this order from its one label; N4+R_noTT draws its graph from one uniform number "
     "per TF and non-TF gene (motifs/n4.py, draw; motifs/n4w.py; motifs/n4r.py). Not taken: another order of the "
     "draws, or labels of their own for the parts of a pilot.",
     "can change the realised replicates and the realised c of N4+R, not their law and no claim; written before any "
     "replicate of the C3 simulation ran"),
    # motifs/n4r.py: N4+R and N4+R_noTT
    ("int_c3_n4_plus_r_1", "module_design",
     "motifs.n4_plus_r, 'the observed residual graph G^U_obs = the K = kappa|T| (kappa = 10) pairs of C with the "
     "largest factor-adjusted score |r^U|' and 'arc weights gamma drawn with replacement from the signed residual "
     "correlations r^U of the edges of G^U_obs': r^U is that of row int_c3_closure_test_1, and the pool holds its "
     "values as they are, also those beyond +-1 (pairs at the lower clip of the bridge, pairs of a gene at the "
     "uniqueness floor); a weight that is too large is handled by the floor omega_j = 0.05 of the key; the pairs of "
     "a gene with fewer than 5 nonzero cells are not ranked for G^U_obs, and ties take the keys of the dataset "
     "(motifs/n4r.py, observed_graph, prepare). Not taken: the pool clipped at +-0.999, as the closure test clips r "
     "before atanh.",
     "can change the N4+R and N4+R_noTT rows wherever the pool holds values beyond +-1: such a weight gives a larger "
     "coefficient than a clipped one, or puts its target gene at the floor at any c; the number of genes at the "
     "floor is recorded per replicate; written before any replicate of the C3 simulation ran"),
    ("int_c3_n4_plus_r_2", "module_design",
     "motifs.n4_plus_r, 'by the secant method on log c (start values c = 1 and c = 0.5, at most 4 evaluations, c in "
     "[0.25, 2]; the evaluated c whose median is closest to the target is kept)': each further c is the secant step "
     "in log c from the last two evaluated points; a step that leaves the interval, however far, is moved to its "
     "end; the two start values count among the 4 evaluations; the search stops early when the last median equals "
     "the target, when the last two medians are equal (no step exists) or when the step gives a c already evaluated; "
     "on a tie the earlier c is kept, and a median that is not finite is never kept (motifs/n4r.py, calibrate). Not "
     "taken: four steps after the two start values, or a step from the two points that bracket the target.",
     "can change c and through it every N4+R and N4+R_noTT row; where no c in [0.25, 2] brings the median pilot "
     "threshold to the observed one, the c kept is an end of the interval or a start value; every evaluated c is "
     "recorded with its median and summarised in sim_motifs_diagnostics.csv; written before any replicate of the C3 "
     "simulation ran"),
    ("int_c3_n4_plus_r_3", "module_design",
     "motifs.n4_plus_r, 'a pilot's tau^U_K is the K-th largest |r^U| over C of the pilot replicate's bridged latent "
     "correlation (motifs.n4 steps (1)-(3) on the TF x V block) after removing Lambda_k Lambda_k' at the fitted "
     "loadings (no refit)': a pilot is a replicate of the model at the current c on all cells, with the floor of "
     "omega applied; steps (1) and (2) take the pilot's own zero fractions and the normal scores of its exact "
     "midranks, whatever ranks the replicates of the cell use; the bridge is inverted for the TF rows; the residual "
     "is divided by sqrt(Psi_a Psi_b) of the fit; the pairs of a gene with fewer than 5 cells above its zero block "
     "in the pilot are left out (motifs/n4r.py, Pilots). Not taken: PIT values in place of the normal scores, the "
     "observed zero fractions in the bridge, or no constant-gene rule in a pilot.",
     "can change c, slightly, and so the N4+R and N4+R_noTT rows; written before any replicate of the C3 simulation "
     "ran"),
    ("int_c3_n4_plus_r_4", "module_design",
     "motifs.n4_plus_r, 'G_R = G^U_obs after 100|E| swaps that keep every node's out- and in-degree within the "
     "pi_R-acyclic TF-TF block and within the TF -> non-TF block': 100|E| attempts, |E| all arcs of G^U_obs, a "
     "refused attempt counting; an attempt draws one arc from all arcs, whose block is the block of the attempt, and "
     "a second arc from that block, and exchanges their targets; refused are equal draws, an arc already present "
     "and, in the TF-TF block, a self-loop or an arc against pi_R; no mixing rule is applied (motifs/n4r.py, "
     "rewire). Not taken: 100|E| accepted swaps, 100 attempts per arc within each block, or both arcs drawn from all "
     "arcs.",
     "can change, slightly, how far G_R lies from G^U_obs and so Tri* of N4+R; written before any replicate of the "
     "C3 simulation ran"),
    ("int_c3_n4_plus_r_5", "module_design",
     "motifs.n4_plus_r, 'a random TF -> non-TF bipartite residual graph whose TF out-degrees are the TF-non-TF "
     "degrees of G_obs at kappa = 10, targets drawn uniformly without duplicate arcs and no TF-TF arcs, with the "
     "weights, calibration and B of N4+R': G_obs is the observed S1 network at kappa = 10, not G^U_obs; the "
     "out-degree of a TF is the number of its non-TF neighbours there, so the graph has fewer than K arcs; every "
     "replicate draws a new graph; c and the weight pool are those of the N4+R run of the same dataset, without "
     "pilots of its own (motifs/n4r.py, prepare_nott, bipartite). Not taken: the full degree of a TF in G_obs, the "
     "degrees of G^U_obs, or a calibration of its own.",
     "can change the N4+R_noTT rows (replicates 0 to 49 of the arm-M cells with phi = 0); written before any "
     "replicate of the C3 simulation ran"),
    # motifs/pipeline.py, sim/motifs/replicate.py: the analysis of a dataset and its records
    ("int_c3_methods_1", "module_design",
     "sim.motifs_methods, 'N4_k (motifs.n4) with B = 39 at k* (theta, theta^cal with B_deg = 20 inner N3b graphs, "
     "theta^M)' and 'Monte Carlo p-values: two-sided with shared.p_value_empirical': every N4 run gives three Monte "
     "Carlo tests against its replicates, of Tri, of M and of the calibrated ratio Tri / E_N3b[Tri | G]; in the test "
     "the ratio of the observed network takes the mean over its first 20 N3b graphs, as each replicate takes 20 "
     "inner graphs, so that the 40 values are exchangeable under the N4 world, while the estimate theta^cal takes "
     "all B graphs of the observed network, as motifs.estimands states; a ratio that is not finite makes the test a "
     "failure (motifs/pipeline.py, n4_block). Not taken: the observed ratio with all 199 graphs in the test, which "
     "gives the observed value less noise than a replicate's.",
     "can change the size and power rows of the calibrated N4 test in sim_motifs_size_power.csv; written before any "
     "replicate of the C3 simulation ran"),
    ("int_c3_methods_2", "module_design",
     "sim.motifs_methods, which names N4 'at k0 on reps 0-49', 'k-misspecification: k in {ceil(k0/2), 2k0 + 2} ... "
     "on reps 0-49 of the null and phi = 1.0 cells with k0 in {3, 8}' and the 'N5 oracle ... run as a test', with "
     "sim.motifs_tier2: every N4 run of a replicate (at k*, at k0, at a misspecified k, at the member k) writes the "
     "three tests of row int_c3_methods_1 at the budgets with inner graphs (kappa = 10; in arm A also 2.5) and none "
     "at kappa 5 and 20; two runs of a replicate at the same k are one set of replicates, so a contrast such as k* "
     "against k0 is exactly 0 in a dataset with k* = k0; 'the null cells' of the k-misspecification are the cells "
     "without regulation and with phi = 0, so its rows exist in six cells (k0 in {3, 8}, each without regulation, "
     "with phi = 0 and with phi = 1.0); N5 is a test of Tri only; arm O1 runs the rows that sim.motifs_tier2 lists "
     "and no N4 at k0, k-misspecification, N5, score variant or N3b at another budget (sim/motifs/design.py, reps; "
     "sim/motifs/replicate.py). Not taken: Tri alone at k0 and at a misspecified k, N4 rows at kappa 5 and 20, a "
     "test of M under N5, or the whole arm-M list in arm O1.",
     "can change which rows the size, power and contrast tables hold, and the cost; no number of a row that both "
     "readings have; written before any replicate of the C3 simulation ran"),
    ("int_c3_alpha_1", "module_design",
     "shared.alpha with shared.p_value_empirical, which do not say whether a test calls at p <= alpha or at p < "
     "alpha: every Monte Carlo test of C3 (the graph nulls at B = 199 and at the first 39 graphs, N4, N4+R, N5) "
     "calls when p <= 0.05, two-sided and upper one-sided, with a tolerance of 1e-12 for the rounding of (1 + b)/(B "
     "+ 1), as row int_c1_alpha_1 reads the resampling tests of C1; with B + 1 a multiple of 40 the two-sided test "
     "then has level 0.05 exactly for continuous exchangeable statistics (sim/motifs/replicate.py). Not taken: p < "
     "0.05, under which no two-sided test at B = 39 could reject.",
     "can change every Monte Carlo size and power of C3; the reading taken is the one that gives the test the level "
     "that sim.motifs_methods states; written before any replicate of the C3 simulation ran"),
    ("int_c3_run_rules_1", "module_design",
     "sim.run_rules (ii), 'the status 'decided', 'untestable' or the failure reason', with shared.mc_interval and "
     "motifs.label_oc_rule, 'a failed fit or a non-finite interval': a failure is a method that returned no finite "
     "p-value, estimate, variance or limit (a count of 0 under a logarithm included) or that raised a numerical "
     "error for its own data (a singular matrix, an eigen-solver without convergence, a floating-point or division "
     "error, a residual graph without an edge in N4+R, no block of 10 cells in N4^W); non-convergence at 30 "
     "iterations and Heywood cases are recorded and are not failures; any other error stops the run; a row with a "
     "test and an estimate takes its status from the test, and an estimate that is not finite is counted as a "
     "failure of the estimate next to bias and RMSE; 'untestable' is used only for a closure share of a group "
     "without a triangle (sim/motifs/replicate.py; motifs/pipeline.py). Not taken: one status per row taken from the "
     "estimate, under which a test of Tri with a valid p-value would be lost where Tri_obs = 0.",
     "can change the decided and failed counts of the size, power and label rows in a dataset with a failure, among "
     "them the counts that sim.switch_register entries 7 to 9 read, where a failure counts as the keys state; "
     "written before any replicate of the C3 simulation ran"),
    ("int_c3_run_rules_2", "module_design",
     "sim.run_rules (ii), the same passage, silent on an analysis that needs the result of a failed one: such an "
     "analysis is not run and writes its rows with the failure of the other: without k* every N4 run, N4+R, the "
     "closure test, the jackknife and S2; without the N4 fit at k* the jackknife, the closure test, N4+R, N4+R_noTT "
     "and both score variants; without N4+R, N4+R_noTT; an N4 run needs the N3b graphs of its own budgets only; a "
     "fold fit that fails gives intervals that are not finite at its k and failed closure tests, and no fold is "
     "dropped (sim/motifs/replicate.py; motifs/pipeline.py, jackknife_block). Not taken: the rows of such an "
     "analysis left out, or a failed fold dropped from the jackknife, an estimator with D - 1 folds.",
     "can change the failure counts of the tables in a dataset with a failure, and nothing else; written before any "
     "replicate of the C3 simulation ran"),
    ("int_c3_robustness_1", "module_design",
     "motifs.robustness, 'when min(2k*, 50) = k* (k* = 50) the k member is dropped and the drop is stated', with "
     "sim.motifs_methods: in the simulation a dataset with k* = 50 keeps its member rows, which are those of its "
     "primary analysis and are marked, so it enters the decisive-label rate of the k member with its primary label, "
     "and the number of such datasets is printed (sim/motifs/replicate.py; sim/motifs/tables.py). Not taken: no "
     "member row for such a dataset.",
     "can change the k-member rows of sim_motifs_labels.csv, among them the macro nMotifsKMemberDecisive, only if a "
     "dataset has k_hat = 50; written before any replicate of the C3 simulation ran"),
    # sim/motifs/design.py, sim/motifs/inputs.py, sim/motifs/generator.py: design, inputs and generator
    ("int_c3_streams_2", "module_design",
     "sim.motifs_streams, 'arm PSI dataset r uses every stream of rep r of the M cell k03_phi000 and adds only the "
     "part mutual' and '<dataset> = the label of a replicate': the twelve other generator parts of PSI dataset r "
     "carry the labels of its paired arm-M replicate, so the dataset is the paired dataset with reverse arcs added, "
     "while its method streams (tie keys, null graphs, N4 draws) carry its own label; the PSI cell is no null cell, "
     "and its rates are printed as rejection rates and paired differences, not as sizes (sim/motifs/design.py, "
     "parts; sim/motifs/tables.py). Not taken: the method streams of the paired arm-M replicate as well.",
     "can change the paired differences of sim_motifs_psi.csv within their Monte Carlo error (common method draws "
     "would make them slightly less noisy) and the title of the PSI rates; written before any replicate of the C3 "
     "simulation ran"),
    ("int_c3_real_design_inputs_1", "module_design",
     "sim.motifs_real_design_inputs (ii), 'both weighted by the state shares of (iv)', and (iv), with "
     "sim.motifs_generator, 'mu_c = 2 e_c for c < C and mu_C = 0': the shares are those of the subsample of 20,000 "
     "cells, under which the printed L = 5,125 and sigma_l = 0.673 are reproduced, not those of the 4,000-cell "
     "design; the states are numbered in the order in which (iv) prints them, by decreasing count, so in arm A the "
     "last state, mast cell, is the type without a type dimension (sim/motifs/inputs.py; sim/motifs/generator.py). "
     "Not taken: the shares of the arm-A design (L = 5,124), or the states in alphabetical order.",
     "can change L and sigma_l of arms M, PSI, CLO and O1 in the fourth digit and which state of arm A has the mean "
     "vector 0; written before any replicate of the C3 simulation ran"),
    ("int_c3_generator_1", "module_design",
     "sim.motifs_generator, 'TF propensities w_a = (1 + Pareto(1.5))^g' and 'sources proportional to w, targets "
     "uniform, no duplicate arc, every arc oriented along a seeded random TF order pi': Pareto(1.5) is the Lomax "
     "law, so 1 + Pareto(1.5) is a classical Pareto variable with minimum 1 and shape 1.5; the TF -> target arcs are "
     "drawn first and then the TF -> TF arcs; an arc is a source drawn by w and a target drawn uniformly (for a TF "
     "-> TF arc among the other TFs), a TF -> TF pair is turned so that it runs along pi, and a pair already present "
     "is skipped (sim/motifs/generator.py, propensities, initial_arcs). Not taken: a base of at least 2, or the "
     "target of a TF -> TF arc drawn among the TFs after its source in pi.",
     "can change the law of G* (the out-degrees of the hub TFs among TFs and its count of feed-forward loops) in "
     "every cell with regulation; written before any replicate of the C3 simulation ran"),
    ("int_c3_generator_2", "module_design",
     "sim.motifs_generator, '10|E*| unbiased in/out-degree-, simplicity- and pi-preserving double-edge swaps', with "
     "sim.motifs_methods, 'a fresh unbiased ... rewiring of G* (200|E*| swaps)': the numbers are numbers of "
     "proposals, a refused proposal counting, as the attempts of motifs.graph_nulls; a proposal draws two arcs "
     "uniformly with replacement from all arcs, TF -> TF and TF -> target in one pool, and exchanges their targets; "
     "it is refused when a new arc is present already, is a self-loop or runs against pi; every node keeps its "
     "in-degree and its out-degree, and the number of TF -> TF arcs is kept (sim/motifs/generator.py, rewire). Not "
     "taken: 10|E*| and 200|E*| accepted swaps, or swaps within the TF -> TF arcs and within the TF -> target arcs "
     "apart.",
     "can change how far G* lies from its start graph and an N5 graph from G*, so the law of G* and the N5 rows; "
     "written before any replicate of the C3 simulation ran"),
    ("int_c3_generator_3", "module_design",
     "sim.motifs_generator, 'Fbar_0 = the mean F over 200 states of the unbiased chain taken every |E*| proposals "
     "after the burn-in' and 'until F >= (1 + phi) Fbar_0 ..., at most 200|E*| proposals': a side chain continues "
     "from the burned-in graph and F is read after |E*|, 2|E*|, ..., 200|E*| proposals; the graph of phi = 0 is the "
     "burned-in graph itself, one state of the chain, whose realised phi_hat = F / Fbar_0 - 1 is therefore not "
     "exactly 0; the planting starts from the burned-in graph, checks the target before every proposal, so that a "
     "graph already at its target is kept without a proposal, and accepts a move that leaves F unchanged; phi_hat is "
     "recorded for every graph with arcs (sim/motifs/generator.py, base_graph, plant). Not taken: the last state of "
     "the side chain as the graph of phi = 0, or the target checked every |E*| proposals.",
     "can change the targets of the planted graphs slightly and the realised graphs; the realised phi_hat and the "
     "graphs short of their target are recorded with every dataset and summarised in sim_motifs_diagnostics.csv; "
     "written before any replicate of the C3 simulation ran"),
    ("int_c3_generator_4", "module_design",
     "sim.motifs_generator, 'a fraction psi of the TF->TF arcs of the paired M dataset ... gets its reverse arc' and "
     "'c = 0 removes the reverse arcs and is flagged': the number of reverse arcs is psi times the number of TF -> "
     "TF arcs rounded half up (45 of 150), the arcs being the first of a random permutation; with c = 0 the dataset "
     "has no reverse arc: it is solved as an acyclic model and its triangle provenance has no mutual class "
     "(sim/motifs/generator.py, mutual_arcs; sim/motifs/dsep.py). Not taken: each TF -> TF arc reversed "
     "independently with probability psi, or arcs of weight 0 kept as mutual pairs.",
     "can change the number of mutual pairs of a PSI dataset (fixed, not random) and the provenance classes of a "
     "dataset with c = 0; written before any replicate of the C3 simulation ran"),
    ("int_c3_generator_5", "module_design",
     "sim.motifs_generator, 'each gene loads on one program with probability 0.3', 'donor offsets N(0, 0.3^2 I) "
     "added to the type dimensions of f' and 'each gene standardised': with probability 0.3 a gene has one loading, "
     "on a program drawn uniformly among the k0 programs, type dimensions and unlabelled programs alike; the offset "
     "of a donor is added to the type dimensions of all its cells, whatever their type; each gene of the latent "
     "matrix is centred and scaled to variance 1 over the cells of its own dataset, in replicate, truth and N5 "
     "datasets alike (sim/motifs/generator.py). Not taken: a loading on each program independently with probability "
     "0.3, or scaling by the variance that the model implies.",
     "can change the program structure of every dataset and, through 0.7 x_ij, the count means; under O1 the data "
     "themselves; written before any replicate of the C3 simulation ran"),
    ("int_c3_generator_6", "module_design",
     "sim.motifs_generator, 'alpha_j by root finding so that gene j's expected detection over the dataset's cells "
     "equals its assigned detection', with sim.motifs_real_design_inputs (i), 'gets a detection value drawn ... from "
     "the dataset-level detection': the values are drawn with replacement from the two pools; the expectation is the "
     "mean over the cells of the dataset of the detection probability given their realised libraries and latent "
     "values, so alpha_j is solved again for every dataset, also a truth or N5 dataset; the root is sought in [-30, "
     "0], a target outside the range of that bracket takes its end and is counted; a cell whose counts are all 0 "
     "keeps a row of zeros and is counted (sim/motifs/generator.py). Not taken: drawing without replacement, the "
     "target capped below 1, or such a cell drawn again.",
     "can change the detections of the simulated genes slightly; the upper end of the bracket would set the counts "
     "of a gene with an assigned detection of 1 and, through the cell totals, the normalised values of every gene: "
     "the pools of the reference run hold no detection of 1 (the largest is 0.9958), and the genes at an end of the "
     "bracket are recorded per dataset; written before any replicate of the C3 simulation ran"),
    ("int_c3_streams_3", "module_design",
     "sim.motifs_streams, the parts of a dataset stream, silent on the order of the draws within a part (numerical "
     "and ordering settings that fix the realised draws): the proposals of the burn-in, the side chain, the planting "
     "and an N5 rewiring are index pairs drawn in full from the generator of their label before the chain runs; "
     "after the burn-in the arcs are sorted by source and target, and the later chains and the weights index them in "
     "that order; the part cells is one permutation that moves type, donor and state of a cell together; the donor "
     "library factor is drawn on the part donors, after the offsets; the latent noise is float32; an N5 replicate "
     "draws its rewiring and then its dataset parts from its one label, in a fixed order (sim/motifs/generator.py). "
     "Not taken: a generator inside the compiled chain, the drawn order of the arcs, the library factor on the part "
     "library, or float64 noise.",
     "can change every realised graph and dataset, not their law and no claim; written before any replicate of the "
     "C3 simulation ran"),
    # sim/motifs/truth.py, sim/motifs/dsep.py: truths and triangle provenance
    ("int_c3_truth_1", "module_design",
     "sim.motifs_truth, 'theta_true(k) and theta^cal_true(k) = the generator term, log mean Tri over generator "
     "datasets ..., minus the N4 term, log mean Tri over 200 datasets ..., and likewise for the theta^cal terms (20 "
     "inner N3b graphs per dataset)': for theta^cal the generator term is the logarithm of the mean, over the "
     "generator datasets, of Tri / E_N3b[Tri | G], the form for which the key gives a delta-method standard error, "
     "and the N4 term is the mean over the 200 N4 datasets of log(Tri* / E_N3b[Tri | G*]), the form of estimand E3 "
     "of motifs.estimands, averaged over the large datasets; for theta both terms are logarithms of means, the N4 "
     "term averaged over the large datasets. Both forms of both terms, the mean of logarithms and the logarithm of "
     "the mean, are stored for both statistics with their standard errors, and sim_motifs_bias.csv prints the truth "
     "and the bias with both terms as logarithms of means and with both as means of logarithms as well "
     "(sim/motifs/truth.py, assemble; sim/motifs/tables.py). Not taken as the truth that the labels, the coverage "
     "and the rules read: both terms as means of logarithms, or both as logarithms of means.",
     "can change theta^cal_true by about half the squared coefficient of variation of the ratio over datasets, and "
     "with it the bias, the cross-table and the coverage of theta^cal in arm A, the coverage flag of "
     "motifs.label_oc_rule and the veto of clause (b) of motifs.primary_statistic_rule; written before any replicate "
     "of the C3 simulation ran"),
    ("int_c3_truth_2", "module_design",
     "sim.motifs_truth, 'log mean Tri over ... datasets', silent on a dataset without a triangle: a count of 0 "
     "enters a mean as 0; a mean of logarithms runs over the datasets with a positive value and the others are "
     "counted; a positive count over an N3b mean that is 0 or not finite is left out of the ratio and counted; a "
     "truth with any such dataset is flagged, and a term without a positive value has no value (sim/motifs/truth.py, "
     "summary). Not taken: no truth as soon as one dataset has no triangle, as the estimate theta^cal fails on such "
     "a replicate (row int_c3_estimands_1).",
     "can change theta^cal_true where triangles are few (kappa = 2.5 in arm A; the per-replicate truths of the cells "
     "with k0 = 0 and no regulation): there the N4 term is a mean over the datasets with a triangle while the "
     "estimate fails on a replicate without one, so bias and coverage against a flagged truth compare unlike "
     "quantities; the counts are columns of the truth table; written before any replicate of the C3 simulation ran"),
    ("int_c3_truth_3", "module_design",
     "sim.motifs_truth, 'the truth's MC error is half the difference of the two N4 terms (in A4 the SD of the four "
     "over 2)' and 's_gen the standard error of the generator term over its 200 datasets (delta method)': the N4 "
     "terms are those of the form that the truth uses; the Monte Carlo error is SD / sqrt(J) over the J large "
     "datasets with divisor J - 1 in the SD, which is half the absolute difference at J = 2; s_gen is sd / (sqrt(n) "
     "x mean) of Tri, for theta^cal of the ratio; the lower limit is given where a cell has more than two large "
     "datasets (A4); an arm-M truth, with one large dataset, has no Monte Carlo error and prints two standard "
     "errors, of its generator term and of its N4 term given the large dataset; a truth whose datasets are not all "
     "stored is marked incomplete, has no value, error or lower limit and is read by no table and by no rule "
     "(sim/motifs/truth.py, mc_error, lower_limit, assemble). Not taken: the divisor J, or s_gen of theta^cal as the "
     "standard error of a mean of logarithms.",
     "can change the lower limits that the veto of sim.switch_register entry 7 reads and which datasets the coverage "
     "'excluding datasets whose truth MC error exceeds delta/10' keeps (a truth without a Monte Carlo error is left "
     "out of it); written before any replicate of the C3 simulation ran"),
    ("int_c3_truth_4", "module_design",
     "sim.motifs_truth, 'the generator term over 200 datasets of the cell (its datasets plus fresh ones ...)', 'from "
     "the N4_k fit (motifs.n4) to a large generator dataset' and 'for every k* value realised in the cell (and "
     "min(2k*, 50) in A2 and on A1 reps 0-39; ...)': the R datasets of an arm-A cell are generated again from their "
     "labels and 200 - R new ones are added, and the 50 datasets of an arm-M replicate are all new; the 20 N3b "
     "graphs of a replicate dataset take the first 20 labels of its own analysis, and every chain of a truth runs "
     "100|E| attempts; an N4 dataset of a truth has the n of the target, the zero fractions and the tie keys of the "
     "large dataset and the ranking method that the PIT pilot of the cell chose; truths are computed at the k* of "
     "every replicate of the cell and at the member k of the replicates that have the k member, and a replicate "
     "without k* adds none (sim/motifs/truth.py; sim/motifs/run.py, truth_ks). Not taken: the stored N3b counts of "
     "the replicate's own analysis, exact midranks for every truth dataset, or the member k of every A1 replicate.",
     "can change a truth within its Monte Carlo error and by the PIT error that the pilot bounds, and for which k a "
     "truth exists; a dataset whose k has no complete truth reads 'no truth'; written before any replicate of the C3 "
     "simulation ran"),
    ("int_c3_truth_5", "module_design",
     "sim.motifs_truth, 'and S2 with N4^W at k* on A1 reps 0-39', with sim.motifs_metrics, 'coverage of "
     "theta_true^S2(k*)': kappa = 10 only; the generator term takes the S2 networks of the same 200 datasets; the N4 "
     "term takes 200 datasets of 4,000 cells drawn block by block from the within-block fit to the large dataset, on "
     "the donor x state design of arm A at n = 4,000, each block with the zero thresholds of the same block of the "
     "large fit, with exact within-block midranks and with the eligibility and the W floor of each drawn dataset; "
     "draws and inner graphs carry the labels of the S1 truth dataset with the same index (sim/motifs/truth.py; "
     "motifs/n4w.py, replicate_design). Not taken: the eligibility and the W floor of the large dataset for every "
     "drawn dataset.",
     "can change theta_true^S2 and so the S2 coverage and cross-table of sim_motifs_labels.csv, which no rule reads; "
     "written before any replicate of the C3 simulation ran"),
    ("int_c3_truth_6", "module_design",
     "sim.motifs_truth, 'three single-arc pairs ... = true FFL', 'crossed with program sharing (the three genes load "
     "on one common program: yes or no), with flags for a common parent and for a directed path between two of the "
     "three genes outside the triangle', with sim.motifs_metrics, 'over true-FFL triangles (power)': a true-FFL "
     "triangle is a triangle of that provenance class; a triangle with a pair that carries both arcs is 'mutual' "
     "whatever its other pairs; program sharing reads the loadings of the generator, of which a gene has at most "
     "one, not the loadings that a gene inherits from its regulators; the first flag holds when two of the genes "
     "have a common parent in G* other than the third gene, programs not counting as parents; the second when a "
     "directed path of G* joins two of the genes, in either direction, through at least one node, all of them "
     "outside the triangle (sim/motifs/dsep.py, provenance). Not taken: a true FFL defined by the tests (a triangle "
     "without a d-separated test, which also holds for some cascades and co-regulation triangles), sharing by the "
     "inherited loadings, a common parent of all three genes, or a path through the third gene.",
     "can change the power row of the closure test and the true-FFL share (the definition of a true FFL), the split "
     "of each provenance class by program sharing and the two flag columns of sim_motifs_provenance.csv; written "
     "before any replicate of the C3 simulation ran"),
    # sim/motifs/tables.py: summary tables
    ("int_c3_metrics_1", "module_design",
     "shared.mc_interval, 'untestable replicates and method failures (failed fit, non-finite statistic) are counted "
     "and reported next to the rate', with motifs.label_oc_rule, 'a dataset whose interval is not finite counting as "
     "'excess'' and 'a non-finite interval counting as not covering': every summary rate leaves failures out of x "
     "and n and reports their number; where a rule or a macro counts a failure as an event, the same row holds that "
     "count in columns of its own: the 'excess' and the decisive-label rows of sim_motifs_labels.csv (events plus "
     "failures over R) and the coverage rows (covering intervals over every dataset, an interval that is not finite "
     "counting as not covering); a coverage row therefore carries two labels of shared.coverage_rule, one on the "
     "limits over the finite intervals and one on the limits of the count that the flag of motifs.label_oc_rule "
     "reads; the share of datasets with V_MC + V_MC^g > V_J/2 is taken over the finite intervals, with the number of "
     "the others next to it (sim/motifs/tables.py). Not taken: one count per row, that of the rule.",
     "can change which column a macro of sim.motifs_metrics reads, not a rule: nMotifsAThreeExcess reads the count "
     "with failures, nMotifsDeficitX the count without, and both readings of nMotifsKMemberDecisive stand side by "
     "side; the two coverage labels of a row differ only when an interval is not finite; written before any "
     "replicate of the C3 simulation ran"),
    ("int_c3_metrics_2", "module_design",
     "sim.motifs_metrics, 'printed with the number of its cells whose own Bradley label equals the pooled label next "
     "to the number expected if every cell had size 0.05 ... (binomial arithmetic at each cell's Korn-Graubard "
     "effective size)', with sim.replicate_policy for '<R>': an arm-level row is computed only when every cell of "
     "its pool is complete; its x_r and m_r are the FFL-compatible calls and the triangles with a call of each "
     "dataset; the labels are compared before the wording of the row class; the expected number is the sum over the "
     "cells of the binomial probability of the pooled label at size 0.05 and n = the effective size of the cell "
     "rounded half up to an integer of at least 1; the bootstrap resamples all datasets of the pool together; the R "
     "printed in a label is the number of datasets with at least one decided test or triangle "
     "(sim/motifs/tables.py). Not taken: the expected number at the fractional effective size, a bootstrap "
     "stratified by cell, or the number of datasets of the pool as R.",
     "can change the macros nMotifsClosureCellsCloExp, nMotifsClosureCellsMExp and nMotifsClosureCellsAExp, four "
     "bootstrap intervals and, when a dataset has no decided triangle, the R inside a label; written before any "
     "replicate of the C3 simulation ran"),
    ("int_c3_metrics_3", "module_design",
     "sim.motifs_truth, 'theta^oracle_cell = log(mean_r Tri_obs,r) - log(mean of Tri over the cell's N5 "
     "replicates)', with sim.motifs_metrics, 'the per-rep gap theta_true,r(k*) - theta^oracle_r (estimand gap)': "
     "both means of the cell-level oracle run over the replicates that have N5 replicates, the N5 mean weighted by "
     "their number; a replicate-bootstrap interval of the value is added; the gap is written for theta only, the "
     "oracle being a ratio of triangle counts (sim/motifs/tables.py, oracle_cell). Not taken: mean_r over all R "
     "replicates of the cell, or a gap of theta^cal against the same oracle.",
     "can change the oracle and gap rows of sim_motifs_bias.csv; written before any replicate of the C3 simulation "
     "ran"),
    ("int_c3_metrics_4", "module_design",
     "sim.motifs_metrics, 'with t intervals over the 5 reps of a cell' and 'arm A: bias and RMSE against "
     "theta_true(k*); all with MC standard errors', with shared.mc_interval: in arm M the bias has a t interval over "
     "the replicates with a finite estimate and a complete truth, and the RMSE limits are the square roots of the "
     "limits of the same t interval of the squared errors, the lower one not below 0; in arm A the intervals are "
     "those of shared.mc_interval, with one row over all datasets, each against the truth at its own k*, and one row "
     "per realised k*; an estimate that is not finite is left out and counted, and so is a dataset without a "
     "complete truth (sim/motifs/tables.py). Not taken: normal intervals in arm M.",
     "can change the limits printed next to bias and RMSE in arm M; written before any replicate of the C3 "
     "simulation ran"),
    ("int_c3_metrics_5", "module_design",
     "sim.motifs_metrics, 'contrasts between procedures on the same datasets ... are paired differences with exact "
     "McNemar tests and Newcombe paired 95% intervals (rates) or paired t intervals (bias)': a pair is the two rows "
     "of one replicate; a pair with a failure on either side is left out and counted, never read as a non-event; the "
     "McNemar p-value is min(1, 2 P(Bin(b + c, 1/2) <= min(b, c))); the k0 contrasts pair the cells of two k0 at the "
     "same regulation by replicate, which share G* and its weights (sim/motifs/tables.py). Not taken: a failure "
     "counted as an event in a contrast.",
     "can change n and the limits of a contrast in which a method failed; the paired count of clause (b) of "
     "motifs.primary_statistic_rule is not one of these rows and counts failures as its key states; written before "
     "any replicate of the C3 simulation ran"),
    ("int_c3_metrics_6", "module_design",
     "sim.motifs_metrics, 'the cross-table of dataset labels against the true label (the label of the point "
     "theta_true(k*) against delta)', 'the rate of each label per cell' and 'coverage of theta_true(k*) by the 95% "
     "interval': the true label of a dataset is the label of the truth at its own k*, 'no truth' where no complete "
     "truth with a value is stored (rows int_c3_truth_2 and int_c3_truth_3), and a truth exactly at +-delta reads "
     "'inconclusive'; label rates are taken over the datasets with a finite interval, and the cross-table has a row "
     "'not finite' for the others; an interval covers when lower <= truth <= upper; a coverage row, of a cell or "
     "pooled over A1 to A4, whose datasets include one with a finite interval and no complete truth keeps its counts "
     "and has no rate, no limits and no label; the pooled row is written only when the four cells have all their "
     "replicates (sim/motifs/tables.py). Not taken: label rates over all datasets, a failure being a label of its "
     "own, or the coverage over the datasets that have a truth.",
     "can change the label rates and the cross-table of sim_motifs_labels.csv in a cell with a failure, and whether "
     "a coverage is printed while a truth is missing: none is, so that no coverage of a part of the truths can be "
     "read as final; the counts that the rules read are those of row int_c3_switch_register_1; written before any "
     "replicate of the C3 simulation ran"),
    ("int_c3_size_formula_1", "module_design",
     "motifs.size_formula, 'mu_0 = E[T2] + E[T3], averaged over the graphs of a null world', 'sigma_0 ... averaged "
     "over the graphs of the null world' and 'the k-clique limit ... evaluated at the generator's type sizes in the "
     "arm-M null cells': in a null cell mu_w and sigma_w are the mean and SD (divisor n - 1) of the observed Tri of "
     "its datasets, mu_0 the mean analytic expectation and sigma_0 the mean SD of Tri over the null graphs of the "
     "test, and one predicted size is computed from these means, with 1.96 as the key writes it, next to its Poisson "
     "form, the agreement label and a second prediction that takes the mean Monte Carlo null mean as mu_0; these are "
     "written for the N3b triangle test only, for which the key defines the prediction, and for N3 the analytic "
     "expectation stands next to the Monte Carlo mean; the clique limit is evaluated in the arm-M null cells with "
     "programs at k = k0 and m = 0.3 p / k0, the expected number of genes that load on one program "
     "(motifs/size_formula.py; sim/motifs/tables.py, formula_columns). Not taken: the mean of the predictions of the "
     "datasets, the same prediction for N3 with the N3 values, or the clique limit at the numbers of cells of the "
     "cell types.",
     "can change descriptive columns of sim_motifs_size_power.csv that no rule reads; written before any replicate "
     "of the C3 simulation ran"),
    # sim/motifs/rules.py, sim/motifs/run.py: the switching rules and the command line
    ("int_c3_switch_register_1", "module_design",
     "sim.switch_register, input_tables, 'one row per (entry, cell id, method, candidate, decision) ... with the "
     "integer columns R, n_decided, n_untestable, n_failed and n_events', with motifs.outputs: R is the number of "
     "datasets read, n_decided = R and n_untestable = 0; entry 7 has, per statistic, a row of the 'excess' labels of "
     "A1 and of the 'explained' labels of A4 and, for the coverage flag, a row per cell A1 to A4 at df = "
     "floor(D_Kish) - 1 and one at df = D - 1; a cell in which a dataset with a finite interval has no complete "
     "truth gets no coverage row, so the flag is then 'not evaluated'; in the companion table of A4 the truth, its "
     "Monte Carlo error and its lower limit are empty for a dataset without a complete truth, so that clause (b) of "
     "motifs.primary_statistic_rule is then not evaluable; entry 8 has one row per statistic, since the statistic "
     "that entry 7 chooses is not known when the table is written; entry 9 has a row per cell and statistic with "
     "n_events = 0 and n_failed = the values of v_s that are not finite (sim/motifs/tables.py; sim/motifs/rules.py). "
     "Not taken: one pooled coverage row, or a coverage row and truth limits computed on a part of the truths.",
     "can change what the rules of entries 7 to 9 read only through an absent row or an empty truth (the flag 'not "
     "evaluated' and a clause (b) that is not evaluable, in place of values computed on a part of the truths); "
     "written before any replicate of the C3 simulation ran"),
    ("int_c3_primary_statistic_rule_1", "module_design",
     "motifs.primary_statistic_rule, clause (b) and 'clause (b) is evaluable only if, for both statistics and at "
     "every k* value realised in A4, the lower 95% limit of the truth ... exceeds delta', with motifs.label_oc_rule, "
     "'the false-'explained' count of s = the number of the 40 A4 datasets labelled 'explained'', and "
     "sim.motifs_metrics, 'NaN when clause (b) of motifs.primary_statistic_rule is not computed': every 'explained' "
     "label of an A4 dataset counts as false, the truth being read by the veto and not per dataset; the veto needs a "
     "finite lower limit above delta, strictly, in every row of the companion table that is read, and a row without "
     "a limit makes clause (b) not evaluable; clause (b) counts as computed when it is read, that is when both "
     "statistics pass and no row of the entry is absent: only then does the outcomes file hold the paired difference "
     "of the two rates, its Newcombe limits (method 10, with the exact normal quantile) and the pass of the clause, "
     "also when the veto applies, in which case the clause reads 'fail'; otherwise these cells are empty, with the "
     "reason in the note (sim/motifs/rules.py, primary_statistic). Not taken: an 'explained' label counted only "
     "where the truth of its dataset exceeds delta, rows without a limit skipped, the difference written whenever "
     "the companion table is complete, or left empty also under the veto.",
     "can change app.motifs_primary_statistic only towards the protected value, when a truth limit is missing, and "
     "whether the macros nMotifsAFourExplainedDiff, nMotifsAFourExplainedDiffLo and nMotifsAFourExplainedDiffHi hold "
     "numbers when the veto applies; a paired contrast of the labels of the two statistics on A4, with the pairs "
     "that hold a failure left out (row int_c3_metrics_5), is a row of sim_motifs_paired.csv in every case; written "
     "before any replicate of the C3 simulation ran"),
    ("int_c3_switch_rules_1", "module_design",
     "sim.switch_rules (ii), 'a named or check cell whose decided fraction n_decided / R is below 0.5 fails the "
     "rule', with sim.replicate_policy, 'a switching rule reads replicates r < R of its rows', and the rule keys of "
     "sim.switch_register entries 7 to 9, for rows that are absent or incomplete: in entry 7 the pass of a statistic "
     "whose A1 row has a decided fraction below 0.5 reads 'undetermined', and the pass condition is read before the "
     "fail condition; entry 7 is unevaluable when a row that it reads has no decided dataset or when an A4 dataset r "
     "< R lacks one of the two statistics in the companion table; entry 8 has no decided-fraction clause, being a "
     "defect test on a lower limit, and when entry 7 is unevaluable it is evaluated on the protected statistic "
     "theta^cal, while the coverage flag is then not computed and reads 'not evaluated', the only value that "
     "sim.motifs_metrics allows next to an unevaluable entry 7; in entry 9 a value of v_s that is not finite or is "
     "negative, and a dataset counted in R without a row in the companion table, count as +infinity, N0 is the "
     "number of datasets read, from which the order statistic is derived, and a cell without a row makes the entry "
     "unevaluable (sim/motifs/rules.py). Not taken: 'fail' in place of 'undetermined', entry 8 unevaluable whenever "
     "entry 7 is, the coverage flag computed on theta^cal while entry 7 is unevaluable, or the rules evaluated on "
     "the rows that exist.",
     "can change a setting on incomplete tables only, towards the protected value, and the outcome word of entry 8 "
     "when entry 7 is unevaluable; on the complete tables of arm A, in which every dataset is testable, nothing; "
     "written before any replicate of the C3 simulation ran"),
    ("int_c3_tier2_1", "module_design",
     "sim.motifs_tier2, 'the Tier 1 cost recorded by sim_motifs (the summed wall seconds, in process-hours, of every "
     "Tier 1 replicate, timing-only dataset, pilot and truth run ...) plus 8.2 CPU-h ... is <= the C3 simulation "
     "budget', with sim.cut_order for the rounding: one process-hour is 3,600 wall seconds of one process, whatever "
     "its number of threads; the sum takes the stored wall seconds of the analysis of every Tier 1 replicate, of "
     "every pilot (the generation of its timing-only dataset included) and of every truth unit, and not the time "
     "spent waiting for the machine, the replicates of a part lost with a stopped process, the table commands or a "
     "trial run in another folder; the sum is rounded half up to 0.1 before 8.2 is added and the result compared "
     "with 95 (sim/motifs/run.py, timing, tier2_condition). Not taken: the CPU seconds of the processes, which on "
     "two threads exceed the wall seconds.",
     "can change no simulated number; it is the figure on which the Tier 2 cells (arm O1) run or not, so whether "
     "their tables exist: the key says wall seconds, the budget of row sim_motifs_budget is in CPU-h, and with two "
     "threads per process the CPU time can be up to twice the figure that is compared; written before any replicate "
     "of the C3 simulation ran"),
]

# Departures from the keys in the C3 code: one choice between two keys that disagree, the process clauses that
# are not implemented (point (2) of proc_after_f1), by key, an added table and the inputs table
DEVIATIONS = [
    ("dev_c3_closure_reps", "module_design",
     "sim.motifs_methods, 'the closure test (motifs.closure_test) at k*, kappa = 10, on reps 0-49 of every cell "
     "(every rep of a cell whose R is below 50)', against sim.motifs_metrics, 'size M over the triangles whose "
     "intersection-union null holds in the three arm-M phi = 0 cells (300 datasets; ...)': the two texts disagree "
     "for the three arm-M cells with phi = 0, whose R is 100. The closure test runs on every replicate of these "
     "three cells, so that the pooled size M has the 300 datasets of the metrics key; the method list is not "
     "followed for them. It runs on replicates 0 to 49 of the three arm-M cells without regulation, as the method "
     "list states, and on every replicate of every other cell with a closure test (sim/motifs/design.py, reps, "
     "closure_pool). Not taken: the method list as written, with the pooled size M over 150 datasets.",
     "adds the closure test, with its 10 fits on pseudo-donor groups, on 150 datasets; changes the precision of the "
     "pooled size M, the R in its label and the per-cell closure rows of these three cells (100 datasets in place of "
     "50), and no other row; one of the two texts is departed from under either reading; written before any "
     "replicate of the C3 simulation ran"),
    ("dev_c3_timing_rule", "module_design",
     "sim.motifs_tier1 with sim.cut_order and sim.budget, the timing rule of C3, and sim.motifs_tier2; not "
     "implemented under row proc_after_f1: the 'timing reductions, each a dated decision-log row decided on compute "
     "records only', their projection against the budget before the first replicate, the reductions (1) to (4) and "
     "the sim_cap row that would follow them: no reduction is applied, every cell and method row runs at the R of "
     "its design key, and no method is timed on a timing-only dataset. The PIT pilot of motifs.n4 (6), which the "
     "keys run 'as part of this timing rule', is kept as the keys state it: a command of its own runs it once per "
     "cell with N4 replicates on the timing-only dataset timing0 of the cell, the only timing-only dataset that "
     "exists, and stores the outcome; the run command starts no replicate while a selected cell lacks its outcome; a "
     "fallback to exact midranks enters no projection. The cost is measured, not projected: a command sums the wall "
     "times stored with the replicates, the pilots and the truth units and prints the process-hours per cell, "
     "method, arm and tier next to the 95 CPU-h of row sim_motifs_budget, with the condition of sim.motifs_tier2 "
     "(row int_c3_tier2_1); whether Tier 2 runs is not decided or recorded by code.",
     "enforcement by code only: every replicate count is that of its design key, so no simulated number or table "
     "changes; the ranking method of a cell is set as the keys state, from its timing-only dataset alone; a "
     "reduction, or a cut of Tier 2, would be an author's decision and a dev_ row of module after_f1; written before "
     "any replicate of the C3 simulation ran"),
    ("dev_c3_run_rules", "module_design",
     "sim.run_rules, with the same clauses of sim.motifs_metrics and sim.motifs_streams; not implemented under row "
     "proc_after_f1: (i) 'the tables command refuses an incomplete block': the tables command writes the rows of the "
     "cells whose replicates are all stored and computes a pooled row only when every cell of its pool is complete, "
     "so the tables of the complete cells can be written while a tier is incomplete; it lists the cells short of "
     "their R and the truths that are not complete, and while either list has an entry the outcomes of the rules are "
     "not written, unless an option asks for them, in which case every row of the outcomes file says that it was "
     "written from an incomplete run; (ii) the content SHA-256 of each cell's replicate records and their canonical "
     "CSV form (the tables are plain CSV), and the timing file 'read only after its block completes': wall time and "
     "peak memory are stored with the records, the seconds of each method of a replicate are rows of the records, "
     "and the progress line of a replicate and two commands show, at any time, wall times, the replicates stored, "
     "the pilot outcomes, the k* and member k of the stored replicates, from which the truths are planned, and the "
     "number of replicates without a k*, never a decision, p-value, estimate or label; (iv) the simulation stage "
     "does not call freeze_guard('F1'); (v) 'timing-only datasets ..., never a replicate stream': a trial run of the "
     "first replicates of each cell uses their replicate streams; in a scratch folder its records and its tables "
     "stay in that folder and the run draws the same datasets again, and in the output folder its records are kept.",
     "enforcement by code, no statistic: no simulated number, table value or rule changes; that no summary table is "
     "read before its tier is complete rests on the order in which the commands are given, while the outcomes of the "
     "rules are held back by the commands; wall times of replicates are seen before a tier is complete, and the "
     "manuscript states that enforcement by code stopped at F1; clause (vi) holds, no command running a replicate "
     "index at or above R; the limit of shared.max_heavy_processes is kept by the operator, who starts two processes "
     "at most; written before any replicate of the C3 simulation ran"),
    ("dev_c3_switch_outcomes", "module_design",
     "sim.switch_register (input_tables, companion_tables, r_check, outputs) with sim.switch_rules (v), "
     "motifs.outputs, motifs.label_oc_rule and motifs.primary_statistic_rule; not implemented under row "
     "proc_after_f1: the content SHA-256 of the records and of the two companion tables in the rows of "
     "sim_motifs_switch_inputs.csv, and the canonical CSV form (the tables are plain CSV); the refusal of a row "
     "whose replicate count, range or hash differs (an absent row is read as in row int_c3_switch_rules_1); 'the "
     "rule outcomes ... are rows of switch_outcomes.csv written by 'decisions switches' ..., never by sim_motifs': "
     "entries 7 to 9 and the coverage flag are evaluated by the rules module of the simulation "
     "(sim/motifs/rules.py), called by the tables command and by a command of its own, on the three switch tables of "
     "the tables folder, once every selected cell has its replicates and every truth that is read is complete (row "
     "dev_c3_run_rules), and written to sim_motifs_switch_outcomes.csv, which the macros of sim.motifs_metrics then "
     "read in place of switch_outcomes.csv; that file has columns of its own, with the operating characteristic as "
     "numbers and the reason of an unevaluable outcome in a column, and lacks the low-resolution and low-protection "
     "flag columns, the input SHA-256, the decision rows switch.<app key> and --check; 'recomputes every limit' of "
     "sim.switch_rules (v): the lower limit of each A4 truth is read from the companion table, which holds the "
     "truth, its Monte Carlo error and that limit, while the Clopper-Pearson and Newcombe limits and the order "
     "statistic of entry 9 are computed by the rule from the counts, labels and values.",
     "enforcement by code only: the criteria, the replicate ranges read and the limits are those of the keys, so no "
     "setting changes; the operating characteristics are computed by binomial arithmetic at the R of the rows as run "
     "and equal the figures of the register at the R of the design; the outcomes are those of the switch tables as "
     "last written, so the last tables command is the one given for the final selection of cells (all cells, or Tier "
     "1 if Tier 2 does not run); written before any replicate of the C3 simulation ran"),
    ("dev_c3_diagnostics_table", "module_design",
     "motifs.outputs, the list of the simulation tables (sim_motifs_inputs.csv, sim_motifs_size_power.csv, "
     "sim_motifs_bias.csv, sim_motifs_provenance.csv, sim_motifs_closure.csv, sim_motifs_labels.csv, "
     "sim_motifs_paired.csv, sim_motifs_psi.csv, the switch input table and its two companion tables): the tables "
     "command writes one more table, sim_motifs_diagnostics.csv, which the registered pattern sim_motifs_*.csv "
     "covers: per cell the design and fit facts of its datasets (the realised phi_hat and the graphs short of their "
     "target, the reverse arcs and c of arm PSI, constant genes, the values of k_hat and k*, the ranking method in "
     "force, the datasets in which a null ran at a longer chain, acceptance rates, the iteration and Heywood counts "
     "of the fits, the calibration of N4+R, datasets and replicates without a triangle, the failures by method with "
     "their reasons, and the seconds per method). The p-value QQ data and the distributions of k_hat and k* that "
     "sim.motifs_metrics names are rows of the named tables.",
     "an addition, no departure in a number: no row of the table is a rejection rate, a coverage, a bias or a label, "
     "no rule and no macro reads it, and no named table changes; written before any replicate of the C3 simulation "
     "ran"),
    ("dev_c3_inputs_table", "module_design",
     "sim.motifs_real_design_inputs with sim.design_inputs, 'written, each with its source file, that file's SHA-256 "
     "and its derivation, to data/sagmb/tables/sim_motifs_inputs.csv before the first dataset; sim_motifs refuses to "
     "run when a pinned input's hash differs, and sim_motifs_inputs.csv is a deterministic function of the pinned "
     "inputs whose SHA-256 is recorded in the stage meta': the table is written by a command of the simulation, "
     "inputs, given before the first dataset; it reads the pinned files through the reader of the pinning stage, "
     "which refuses a file whose hash differs, and the reference table by its pinned hash; every other command reads "
     "the table alone, opens no real file and checks no hash, and no stage meta records the SHA-256 of the table; "
     "the same command can build the table again and compare it byte for byte. The table holds the two detection "
     "pools in full, one row per gene of the immune universe U with its Ensembl id, its TF flag and its "
     "dataset-level detection (785 and 9,805 rows), next to the library, hub-share and composition values, so that "
     "the table alone fixes the inputs of the generator.",
     "enforcement by code, and the form of a table: no simulated number changes; the pools are one-gene quantities "
     "of the reference run, and no two-gene quantity is read or written; that the table is a function of the pinned "
     "inputs can be checked with the command, not by a recorded hash; written before any replicate of the C3 "
     "simulation ran"),
]


def rows() -> list[dict]:
    return [dict(id=i, date=DATE, status=s, item=it, note=n) for i, s, it, n in INTERPRETATIONS + DEVIATIONS]
