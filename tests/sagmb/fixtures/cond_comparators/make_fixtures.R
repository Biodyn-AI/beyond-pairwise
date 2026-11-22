#!/usr/bin/env Rscript
# Reference values of tests/sagmb/test_cond_comparators.py (C1 comparators, key sim.cond_methods), from metafor
# and clubSandwich.
#
#   Rscript make_fixtures.R [output.json]        (default: metafor_clubsandwich.json in the working directory)
#
# Needs the R packages metafor, clubSandwich and jsonlite on the library path (R_LIBS).  The values in the
# committed JSON were written by R 4.3.1 with metafor 4.8.0, clubSandwich 0.6.0 and jsonlite 2.0.0; the test reads
# the JSON and does not need R.
#
# hksj: paired donor differences d with variances s (state 1 minus state 2 over the donors with both states) and
#   metafor::rma(yi = d, vi = s, method = "REML", test = "knha"): the REML tau^2, the mean, its Knapp-Hartung
#   standard error, t, the degrees of freedom k - 1, the p-value and the 95% interval.  The Fisher scoring of
#   metafor stops at a change of tau^2 below `threshold` (default 1e-5); the stored values use 1e-12 so that they
#   are the REML estimate to more digits than the test compares (at the boundary the iteration halves its way
#   towards 0 and ends at a positive value below the threshold, which the test reads as 0).  The values at the
#   default threshold are stored next to them (tau2_default, p_default) to show the size of the difference.
# pb1: donor-state rows (zeta, state, donor) and lm(zeta ~ 0 + state) with vcovCR(type = "CR2") clustered on
#   donor (identity working model) and linear_contrast (Satterthwaite) of each state against the unweighted mean
#   of the others.

suppressPackageStartupMessages({
  library(metafor)
  library(clubSandwich)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
out_file <- if (length(args) >= 1) args[1] else "metafor_clubsandwich.json"
set.seed(20261123)

# paired differences as the summary-level simulation draws them: per donor and state n cells, a variance estimate
# floored at 1 / (n - 3), a donor-state effect of variance tau^2 / 2 in each state (the donor effect cancels)
draw_pairs <- function(k, tau, nbar, shift = 0, v_scale = 1) {
  n1 <- pmin(500, pmax(50, round(nbar * rlnorm(k, 0, 0.5))))
  n2 <- pmin(500, pmax(50, round(nbar * rlnorm(k, 0, 0.5))))
  v <- function(n) pmax(1 / (n - 3), 1.06 / (n - 3) * rchisq(k, 19) / 19) * v_scale
  d <- shift + rnorm(k, 0, tau) + rnorm(k, 0, sqrt(1.06 / (n1 - 3) + 1.06 / (n2 - 3)))
  list(d = d, s = v(n1) + v(n2))
}

hedges_start <- function(d, s) max(0, var(d) - mean(s))

one_hksj <- function(name, x) {
  tight <- rma(yi = x$d, vi = x$s, method = "REML", test = "knha",
               control = list(threshold = 1e-12, maxiter = 10000))
  loose <- rma(yi = x$d, vi = x$s, method = "REML", test = "knha")
  list(name = name, d = x$d, s = x$s, hedges_start = hedges_start(x$d, x$s), tau2 = tight$tau2,
       mu = as.numeric(tight$beta), se = tight$se, t = tight$zval, df = tight$ddf, p = tight$pval,
       lo = tight$ci.lb, hi = tight$ci.ub, tau2_default = loose$tau2, p_default = loose$pval)
}

hksj <- list()
add_hksj <- function(name, x) hksj[[length(hksj) + 1]] <<- one_hksj(name, x)

add_hksj("k2", draw_pairs(2, 0.05, 200))
add_hksj("k3", draw_pairs(3, 0.05, 200))
add_hksj("k5_heterogeneous", draw_pairs(5, 0.20, 200, shift = 0.1))
add_hksj("k8_homogeneous", draw_pairs(8, 0, 200))
add_hksj("k8_small_blocks", draw_pairs(8, 0.10, 50, shift = -0.05))
add_hksj("k12_heterogeneous", draw_pairs(12, 0.15, 200, shift = 0.08))
add_hksj("k16_variances_doubled", draw_pairs(16, 0, 200, v_scale = 2))
add_hksj("k17", draw_pairs(17, 0.07, 400))
add_hksj("k24_large_blocks", draw_pairs(24, 0.10, 800, shift = 0.03))
add_hksj("k35", draw_pairs(35, 0.05, 100))
# the Hedges start is positive and the REML estimate is 0: the iteration reaches the boundary by halved steps
repeat {
  x <- draw_pairs(6, 0, 200)
  fit <- rma(yi = x$d, vi = x$s, method = "REML", control = list(threshold = 1e-12, maxiter = 10000))
  if (hedges_start(x$d, x$s) > 1e-4 && fit$tau2 < 1e-10) break
}
add_hksj("k6_boundary_from_positive_start", x)
# very unequal variances
x <- draw_pairs(10, 0.10, 200)
x$s <- x$s * c(0.05, 0.1, 0.5, 1, 1, 1, 2, 5, 10, 20)
add_hksj("k10_unequal_variances", x)

stopifnot(any(vapply(hksj, function(x) x$tau2 < 1e-10, logical(1))),
          any(vapply(hksj, function(x) x$tau2 > 1e-4, logical(1))))

# donor-state rows: every state keeps at least two rows and every donor at least one
draw_rows <- function(K, J, p_row) {
  repeat {
    inc <- matrix(runif(J * K) < p_row, J, K)
    if (all(colSums(inc) >= 2) && all(rowSums(inc) >= 1)) break
  }
  idx <- which(inc, arr.ind = TRUE)
  idx <- idx[order(idx[, 1], idx[, 2]), , drop = FALSE]
  d <- data.frame(donor = idx[, 1], state = idx[, 2])
  d$zeta <- 0.3 + rnorm(J, 0, 0.05)[d$donor] + rnorm(nrow(d), 0, 0.09)
  d
}

one_pb1 <- function(name, d) {
  K <- length(unique(d$state))
  d$f <- factor(d$state)
  fit <- lm(zeta ~ 0 + f, data = d)
  V <- vcovCR(fit, cluster = d$donor, type = "CR2")
  C <- matrix(-1 / (K - 1), K, K)
  diag(C) <- 1
  lc <- do.call(rbind, lapply(seq_len(K), function(k) {
    as.data.frame(linear_contrast(fit, vcov = V, contrasts = C[k, , drop = FALSE], level = 0.95,
                                  test = "Satterthwaite", p_values = TRUE))
  }))
  list(name = name, zeta = d$zeta, state = d$state, donor = d$donor, mu = unname(coef(fit)),
       est = lc$Est, se = lc$SE, df = lc$df, p = lc$p_val, t = lc$Est / lc$SE)
}

pb1 <- list(
  one_pb1("k4_j8_incomplete", draw_rows(4, 8, 0.70)),
  one_pb1("k2_j6_incomplete", draw_rows(2, 6, 0.80)),
  one_pb1("k4_j4_complete", {
    d <- expand.grid(state = 1:4, donor = 1:4)[, c("donor", "state")]
    d$zeta <- 0.3 + rnorm(4, 0, 0.05)[d$donor] + rnorm(16, 0, 0.09)
    d
  }),
  one_pb1("k3_j12_incomplete", draw_rows(3, 12, 0.75))
)

out <- list(
  generator = list(R = R.version.string, metafor = as.character(packageVersion("metafor")),
                   clubSandwich = as.character(packageVersion("clubSandwich")), seed = 20261123),
  hksj = hksj,
  pb1 = pb1
)
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = 1, na = "null"), out_file)
cat("wrote", out_file, "with", length(hksj), "HKSJ cases and", length(pb1), "PB1 designs\n")
for (x in hksj) {
  cat(sprintf("%-34s k=%2d start=%.5f tau2=%.3e (default %.3e) t=%7.3f p=%.5f (default %.5f)\n", x$name,
              length(x$d), x$hedges_start, x$tau2, x$tau2_default, x$t, x$p, x$p_default))
}
for (x in pb1) {
  cat(sprintf("%-20s N=%2d K=%d J=%2d df=[%.2f, %.2f]\n", x$name, length(x$zeta), length(x$mu),
              length(unique(x$donor)), min(x$df), max(x$df)))
}
