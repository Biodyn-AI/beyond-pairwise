#!/usr/bin/env Rscript
# Reference values of tests/sagmb/test_cond_stage2.py (C1 stage 2, key cond.stage2), from clubSandwich and metafor.
#
#   Rscript make_fixtures.R [output.json]        (default: clubsandwich_cr2.json in the working directory)
#
# Needs the R packages clubSandwich, metafor and jsonlite on the library path (R_LIBS).  The values in the
# committed JSON were written by R 4.3.1 with clubSandwich 0.6.0, metafor 4.8.0 and jsonlite 2.0.0; the test
# reads the JSON and does not need R.
#
# Each design is a small set of donor-state rows of one edge (zeta, v, state, donor): unbalanced, a donor need
# not have a row in every state.  Per design the script stores
#   * the moment tau^2 and Q, written out here from the formula of the key, and the DerSimonian-Laird values of
#     metafor::rma.uni (the same estimator; the script stops if the two differ);
#   * the weighted fit with w = 1 / (v + tau^2): state means and their CR2 covariance clustered on donor with the
#     working model Phi = W^-1 (vcovCR, type "CR2", inverse_var = TRUE, so that the target is the inverse of the
#     weight matrix; the script stops if the general formulas with target = 1 / w and inverse_var = FALSE, or the
#     clubSandwich method for rma.uni objects, give another matrix or other degrees of freedom).  A target passed
#     together with inverse_var = TRUE is not used here: lm weights are rescaled to mean one inside clubSandwich,
#     and its inverse-variance shortcut for the degrees of freedom then needs the target on that scale;
#   * coef_test (Satterthwaite) of every state mean;
#   * linear_contrast (Satterthwaite, 95% interval, p-value) of every state against the unweighted mean of the
#     others, and the TREAT p-value at m = 0.1 from pt();
#   * Wald_test (HTZ) of equal state means, and of the null that every contrast equals a given value delta0;
#   * the same with unit weights (ordinary least squares, identity working model), which a comparator uses.

suppressPackageStartupMessages({
  library(clubSandwich)
  library(metafor)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
out_file <- if (length(args) >= 1) args[1] else "clubsandwich_cr2.json"
M_MARGIN <- 0.1
set.seed(20261122)

moment_tau2 <- function(zeta, v, X) {
  w0 <- 1 / v
  XtW <- t(X * w0)
  M0 <- solve(XtW %*% X)
  mu0 <- M0 %*% XtW %*% zeta
  Q <- sum(w0 * (zeta - X %*% mu0)^2)
  denom <- sum(w0) - sum(diag(M0 %*% t(X * w0^2) %*% X))
  list(tau2 = max(0, (Q - (nrow(X) - ncol(X))) / denom), Q = Q)
}

# rows of a random incomplete design: every state keeps at least `min_rows` rows and every donor at least one
draw_rows <- function(K, J, p_row, min_rows = 2) {
  repeat {
    inc <- matrix(runif(J * K) < p_row, J, K)
    if (all(colSums(inc) >= min_rows) && all(rowSums(inc) >= 1)) break
  }
  idx <- which(inc, arr.ind = TRUE)
  idx <- idx[order(idx[, 1], idx[, 2]), , drop = FALSE]
  data.frame(donor = idx[, 1], state = idx[, 2])
}

# donor-state values as the summary-level simulation draws them: v = 1.06 / (n - 3), its estimate floored at
# 1 / (n - 3), a donor and a donor-state effect of variance tau^2 / 2 each
draw_values <- function(rows, mu, tau, nbar, v_scale = 1) {
  N <- nrow(rows)
  n <- pmin(500, pmax(50, round(nbar * rlnorm(N, 0, 0.5))))
  v_true <- 1.06 / (n - 3)
  v_hat <- pmax(1 / (n - 3), v_true * rchisq(N, 19) / 19) * v_scale
  b <- rnorm(max(rows$donor), 0, tau / sqrt(2))
  u <- rnorm(N, 0, tau / sqrt(2))
  zeta <- mu[rows$state] + b[rows$donor] + u + rnorm(N, 0, sqrt(v_true))
  cbind(rows, zeta = zeta, v = v_hat)
}

contrast_matrix <- function(K) {
  C <- matrix(-1 / (K - 1), K, K)
  diag(C) <- 1
  C
}

treat_p <- function(est, se, df, m) {
  t <- abs(est / se)
  pt(-(t - m / se), df) + pt(-(t + m / se), df)
}

analyse <- function(d, w, delta0) {
  K <- length(unique(d$state))
  d$f <- factor(d$state)
  if (is.null(w)) {
    fit <- lm(zeta ~ 0 + f, data = d)
    V <- vcovCR(fit, cluster = d$donor, type = "CR2")
    w <- rep(1, nrow(d))
  } else {
    d$w <- w
    fit <- lm(zeta ~ 0 + f, data = d, weights = w)
    V <- vcovCR(fit, cluster = d$donor, type = "CR2", inverse_var = TRUE)
  }
  V_general <- vcovCR(fit, cluster = d$donor, type = "CR2", target = 1 / w, inverse_var = FALSE)
  stopifnot(max(abs(as.matrix(V) - as.matrix(V_general))) < 1e-10 * max(abs(as.matrix(V))),
            max(abs(coef_test(fit, vcov = V, test = "Satterthwaite")$df_Satt -
                    coef_test(fit, vcov = V_general, test = "Satterthwaite")$df_Satt)) < 1e-8)
  ct <- coef_test(fit, vcov = V, test = "Satterthwaite")
  C <- contrast_matrix(K)
  lc <- do.call(rbind, lapply(seq_len(K), function(k) {
    as.data.frame(linear_contrast(fit, vcov = V, contrasts = C[k, , drop = FALSE], level = 0.95,
                                  test = "Satterthwaite", p_values = TRUE))
  }))
  q <- K - 1
  eq <- Wald_test(fit, constraints = constrain_equal(1:K), vcov = V, test = "HTZ")
  # the null "every contrast equals delta0": K - 1 of the K contrasts (they sum to zero)
  d0 <- Wald_test(fit, constraints = C[seq_len(q), , drop = FALSE], vcov = V,
                  null_constant = delta0[seq_len(q)], test = "HTZ")
  list(
    mu = unname(coef(fit)), V = unname(as.matrix(V)),
    mean_se = ct$SE, mean_df = ct$df_Satt, mean_p = ct$p_Satt,
    contrast = list(est = lc$Est, se = lc$SE, df = lc$df, lo = lc$CI_L, hi = lc$CI_U, p = lc$p_val,
                    p_treat = treat_p(lc$Est, lc$SE, lc$df, M_MARGIN)),
    omnibus = list(F = eq$Fstat, df1 = eq$df_num, df2 = eq$df_denom, p = eq$p_val, eta = eq$df_denom + q - 1),
    omnibus_delta0 = list(delta0 = delta0, F = d0$Fstat, df1 = d0$df_num, df2 = d0$df_denom, p = d0$p_val)
  )
}

one_design <- function(name, d) {
  K <- length(unique(d$state))
  X <- model.matrix(~ 0 + factor(d$state))
  mt <- moment_tau2(d$zeta, d$v, X)
  dl <- rma.uni(yi = d$zeta, vi = d$v, mods = ~ 0 + factor(d$state), method = "DL")
  stopifnot(abs(dl$tau2 - mt$tau2) < 1e-12, abs(dl$QE - mt$Q) < 1e-9 * max(1, mt$Q))
  w <- 1 / (d$v + mt$tau2)
  delta0 <- rnorm(K, 0, 0.05)
  delta0 <- delta0 - mean(delta0)
  res <- analyse(d, w, delta0)
  # the clubSandwich method for rma.uni objects uses the same working model
  V_rma <- vcovCR(dl, cluster = d$donor, type = "CR2")
  stopifnot(max(abs(as.matrix(V_rma) - res$V)) < 1e-10 * max(abs(res$V)),
            max(abs(coef_test(dl, vcov = V_rma, test = "Satterthwaite")$df_Satt - res$mean_df)) < 1e-8,
            abs(Wald_test(dl, constraints = constrain_equal(1:K), vcov = V_rma, test = "HTZ")$df_denom -
                res$omnibus$df2) < 1e-8)
  ols <- analyse(d, NULL, delta0)
  c(list(name = name, margin = M_MARGIN, zeta = d$zeta, v = d$v, state = d$state, donor = d$donor,
         tau2 = mt$tau2, Q = mt$Q, tau2_metafor = dl$tau2, QE_metafor = dl$QE, w = w),
    res, list(ols = ols))
}

designs <- list()
add <- function(name, d) designs[[length(designs) + 1]] <<- one_design(name, d)

# 1. three states, six donors, incomplete
add("k3_j6_incomplete", draw_values(draw_rows(3, 6, 0.75), c(0.30, 0.25, 0.40), 0.05, 200))
# 2. two states; the last donor has a row in one state only
add("k2_j5_single_row_donor",
    draw_values(data.frame(donor = c(1, 1, 2, 2, 3, 3, 4, 4, 5), state = c(1, 2, 1, 2, 1, 2, 1, 2, 1)),
                c(0.20, 0.35), 0.05, 200))
# 3. four states, eight donors, larger heterogeneity
add("k4_j8_incomplete", draw_values(draw_rows(4, 8, 0.70), c(0.10, 0.10, 0.30, 0.20), 0.10, 100))
# 4. five states, seven donors
add("k5_j7_incomplete", draw_values(draw_rows(5, 7, 0.80), c(0.30, 0.30, 0.30, 0.30, 0.45), 0.05, 400))
# 5. three states, four donors, complete: contrast df below 4
add("k3_j4_complete_low_df",
    draw_values(expand.grid(state = 1:3, donor = 1:4)[, c("donor", "state")], c(0.20, 0.20, 0.30), 0.05, 200))
# 6. the reported variances doubled, so that the moment estimate is at its floor of zero
add("k3_j10_tau2_zero", draw_values(draw_rows(3, 10, 0.80), c(0.30, 0.30, 0.30), 0, 200, v_scale = 2))
# 7. eight states, twelve donors, sparse
add("k8_j12_sparse", draw_values(draw_rows(8, 12, 0.60), seq(0.10, 0.45, length.out = 8), 0.07, 150))
# 8. four states, five donors: an omnibus below its testability floor
add("k4_j5_incomplete", draw_values(draw_rows(4, 5, 0.85), c(0.25, 0.30, 0.35, 0.30), 0.05, 200))

stopifnot(any(vapply(designs, function(x) x$tau2 == 0, logical(1))),
          any(vapply(designs, function(x) x$tau2 > 0, logical(1))))

out <- list(
  generator = list(R = R.version.string, clubSandwich = as.character(packageVersion("clubSandwich")),
                   metafor = as.character(packageVersion("metafor")), seed = 20261122),
  designs = designs
)
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = 1, na = "null"), out_file)
cat("wrote", out_file, "with", length(designs), "designs\n")
for (x in designs) {
  cat(sprintf("%-26s N=%2d K=%d J=%2d tau2=%.5f df=[%.2f, %.2f] omnibus df2=%.2f\n", x$name, length(x$zeta),
              length(x$mu), length(unique(x$donor)), x$tau2, min(x$contrast$df), max(x$contrast$df),
              x$omnibus$df2))
}
