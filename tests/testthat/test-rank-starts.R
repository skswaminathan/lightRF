# Copyright (C) 2026 Shreyas Swaminathan
# SPDX-License-Identifier: GPL-3.0-only

test_that("repeated proposals at a sole admissible boundary produce a valid split", {
  # The rank interval is 40:50, but only index 50 can split the tied feature.
  # All five stratified proposals therefore snap to the same boundary.
  signal <- rep(c(0, 1), c(50L, 550L))
  x <- cbind(signal = signal, constant = 1)
  for (task in c("regression", "classification")) {
    y <- if (task == "regression") 2 + 3 * signal else
      factor(ifelse(signal == 0, "low", "high"), levels = c("low", "high"))
    for (presort in c(FALSE, TRUE)) {
      fit <- function(starts) lightRF(
        x, y, num.trees = 2L, sample_size = nrow(x), replace = FALSE,
        min_leaf = 40L, max_depth = 3L, mtry = 2L, seed = 8471L,
        oob.error = FALSE, num.threads = 1L,
        gd_args = list(n_starts = starts, n_hybrid = 0L, presort = presort)
      )
      one <- fit(1L)
      five <- fit(5L)
      expect_identical(five$packed_trees, one$packed_trees)
      expect_identical(predict(five, x), predict(one, x))
      expect_equal(predict(five, x), y)
      for (tree in five$packed_trees) {
        expect_false(tree$is_leaf[[1L]])
        expect_equal(tree$feature[[1L]], 1L)
        expect_equal(tree$threshold[[1L]], 0.5)
        expect_equal(length(tree$is_leaf), 3L)
      }
    }
  }
})
