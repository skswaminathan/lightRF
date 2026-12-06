# Copyright (C) 2026 Shreyas Swaminathan
# SPDX-License-Identifier: GPL-3.0-only

test_that("range routing preserves bootstrap order and candidate ties across subtrees", {
  set.seed(339L)
  n <- 113L
  p <- 257L
  x <- matrix(sample.int(9L, n * p, replace = TRUE), nrow = n)
  x[, 2L] <- 1
  y <- 1e12 + x[, 1L] + x[, 5L] / 8 + sin(seq_len(n))
  # The oversampled root exceeds the per-worker sorted-view budget. The
  # small subsample exercises rank-based initialization without a count table.
  for (size in c(17L, 38000L)) {
    fit <- function(presort) small_forest(x, y, num.trees = 3L, sample_size = size,
      replace = size > n, mtry = 4L, min_leaf = 2L, max_depth = 7L,
      num.threads = 2L, oob.error = TRUE, importance = "impurity",
      store_inbag_counts = TRUE, gd_args = list(n_hybrid = 250L, presort = presort))
    ranked <- fit(TRUE)
    local <- fit(FALSE)
    expect_identical(ranked$packed_trees, local$packed_trees)
    expect_identical(ranked$inbag, local$inbag)
    expect_identical(ranked$inbag_counts, local$inbag_counts)
    expect_identical(ranked$oob_predictions, local$oob_predictions)
    expect_identical(importance(ranked), importance(local))
  }
})

test_that("presorting is the default for regression and classification", {
  x <- cbind(signal = rep(-3:4, each = 6L), noise = cos(seq_len(48L)))
  for (task in c("regression", "classification")) {
    y <- if (task == "regression") x[, "signal"]^2 + x[, "noise"] else
      factor(x[, "signal"] + x[, "noise"] > 0)
    default <- small_forest(x, y,
      importance = "permutation", gd_args = list(n_hybrid = 0L))
    explicit <- small_forest(x, y,
      importance = "permutation",
      gd_args = list(n_hybrid = 0L, presort = TRUE))
    expect_identical(default$split_ordering, "presort")
    expect_identical(explicit$split_ordering, "presort")
    expect_identical(default$packed_trees, explicit$packed_trees)
    expect_identical(default$inbag, explicit$inbag)
    expect_identical(predict(default, x), predict(explicit, x))
    expect_identical(default$oob_predictions, explicit$oob_predictions)
    expect_identical(default$oob_counts, explicit$oob_counts)
    expect_identical(default$oob_error, explicit$oob_error)
    expect_identical(importance(default), importance(explicit))
  }
})

test_that("presort and node sorting agree with ties, bootstrap samples, and threads", {
  x <- cbind(signal = rep(-3:4, each = 6L),
    tied = rep(c(1, 0, 2), 16L), noise = cos(seq_len(48L)), constant = 1)
  x <- x[c(seq(2L, 48L, 2L), seq(1L, 47L, 2L)), , drop = FALSE]
  for (task in c("regression", "classification")) {
    y <- if (task == "regression") x[, "signal"]^2 + x[, "noise"] else
      factor(x[, "signal"] + x[, "noise"] > 0)
    for (mode in c("impurity", "permutation")) {
      for (n_hybrid in c(0L, 1000L)) {
        local_sort <- small_forest(x, y, mtry = 3L,
          importance = mode, num.threads = 1L,
          gd_args = list(n_hybrid = n_hybrid, presort = FALSE))
        presorted <- small_forest(x, y, mtry = 3L,
          importance = mode, num.threads = 2L,
          gd_args = list(n_hybrid = n_hybrid, presort = TRUE))
        expect_identical(local_sort$split_ordering, "node_sort")
        expect_identical(presorted$split_ordering, "presort")
        expect_true(any(vapply(local_sort$inbag, anyDuplicated, integer(1L)) > 0L))
        expect_identical(presorted$packed_trees, local_sort$packed_trees)
        expect_identical(presorted$inbag, local_sort$inbag)
        expect_identical(predict(presorted, x, predict.all = TRUE),
          predict(local_sort, x, predict.all = TRUE))
        expect_identical(predict(presorted, x), predict(local_sort, x))
        expect_identical(presorted$oob_predictions, local_sort$oob_predictions)
        expect_identical(presorted$oob_counts, local_sort$oob_counts)
        expect_identical(presorted$oob_error, local_sort$oob_error)
        expect_identical(importance(presorted), importance(local_sort))
      }
    }
  }
})

test_that("hybrid search agrees across sorting and thread choices", {
  rows <- seq_len(384L)
  x <- cbind(signal = rep(-3:4, each = 48L), tied = rows %% 3L,
    noise = cos(rows), local_constant = rows > 192L, constant = 1)
  for (task in c("regression", "classification")) {
    y <- if (task == "regression") x[, "signal"]^2 + x[, "noise"] else
      factor((x[, "signal"] + x[, "noise"] > 0) != (rows %% 7L == 0L))
    local_sort <- small_forest(x, y, sample_size = nrow(x), max_depth = 6L,
      mtry = 4L, importance = "impurity", num.threads = 1L,
      gd_args = list(n_starts = 5L, n_hybrid = 250L, presort = FALSE))
    presorted <- small_forest(x, y, sample_size = nrow(x), max_depth = 6L,
      mtry = 4L, importance = "impurity", num.threads = 2L,
      gd_args = list(n_starts = 5L, n_hybrid = 250L, presort = TRUE))
    # The root uses gradient search; a split child must exercise exact search.
    tree <- local_sort$packed_trees[[1L]]
    expect_false(tree$is_leaf[1L])
    n_left <- sum(x[local_sort$inbag[[1L]], tree$feature[1L]] <= tree$threshold[1L])
    children <- c(tree$left[1L], tree$right[1L])
    expect_true(any(c(n_left, nrow(x) - n_left) <= 250L & !tree$is_leaf[children]))
    expect_identical(presorted$packed_trees, local_sort$packed_trees)
    expect_identical(presorted$inbag, local_sort$inbag)
    expect_identical(predict(presorted, x, predict.all = TRUE),
      predict(local_sort, x, predict.all = TRUE))
    expect_identical(predict(presorted, x), predict(local_sort, x))
    expect_identical(presorted$oob_predictions, local_sort$oob_predictions)
    expect_identical(presorted$oob_counts, local_sort$oob_counts)
    expect_identical(presorted$oob_error, local_sort$oob_error)
    expect_identical(importance(presorted), importance(local_sort))
  }
})
