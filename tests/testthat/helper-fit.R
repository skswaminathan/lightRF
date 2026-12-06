# Copyright (C) 2026 Shreyas Swaminathan
# SPDX-License-Identifier: GPL-3.0-only

# All data are generated here; tests need only the installed package.
small_forest <- function(x, y, ...) {
  args <- modifyList(list(
    y = y,
    num.trees = 8L,
    sample_size = max(1L, floor(length(y) * 0.7)),
    min_leaf = 1L,
    max_depth = 3L,
    seed = 8471L,
    num.threads = 1L,
    gd_args = list(n_hybrid = 1000L)
  ), list(...))
  args$x <- x
  do.call(lightRF, args)
}

manual_oob <- function(fit, x) {
  per_tree <- predict(fit, x, predict.all = TRUE, num.threads = 1L)
  if (is.factor(fit$y)) per_tree <- per_tree == levels(fit$y)[2L]
  absent <- vapply(fit$inbag, function(indices) {
    tabulate(indices, nbins = length(fit$y)) == 0L
  }, logical(length(fit$y)))
  counts <- rowSums(absent)
  means <- rowSums(per_tree * absent) / counts
  means[counts == 0L] <- NA_real_
  list(counts = counts, means = means)
}
