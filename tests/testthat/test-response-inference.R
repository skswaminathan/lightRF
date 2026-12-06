# Copyright (C) 2026 Shreyas Swaminathan
# SPDX-License-Identifier: GPL-3.0-only

test_that("response type chooses the task and its defaults", {
  x <- matrix(sin(seq_len(32L * 16L)), nrow = 32L)
  numeric_y <- rep(c(0, 1), 16L)
  factor_y <- factor(numeric_y, labels = c("control", "treated"))
  regression <- small_forest(x, numeric_y, min_leaf = NULL)
  classification <- small_forest(x, factor_y, min_leaf = NULL)

  expect_identical(regression$task, "regression")
  expect_equal(regression$mtry, 5L)
  expect_equal(regression$min_leaf, 5L)
  expect_type(predict(regression, x), "double")
  expect_identical(classification$task, "binary_classification")
  expect_equal(classification$mtry, 4L)
  expect_equal(classification$min_leaf, 1L)
  expect_identical(classification$classes, levels(factor_y))
  expect_identical(classification$y, factor_y)
  expect_equal(classification$y_encoded, numeric_y)
})

test_that("factor levels determine encoding, labels, and probability columns", {
  x <- cbind(signal = rep(-3:4, each = 4L), noise = cos(seq_len(32L)))
  positive <- x[, "signal"] > 0
  for (labels in list(c("control", "treated"), c("treated", "control"), c("1", "0"))) {
    y <- factor(ifelse(positive, labels[2L], labels[1L]), levels = labels)
    encoded <- as.numeric(y) - 1
    fit <- small_forest(x, y, importance = "permutation")
    reference <- small_forest(x, factor(encoded, levels = 0:1), importance = "permutation")
    expected <- factor(labels[as.integer(predict(reference, x))], levels = labels)
    probability <- predict(fit, x, type = "prob")
    positive_probability <- unname(predict(reference, x, type = "prob")[, "1"])

    expect_identical(fit$classes, labels)
    expect_equal(fit$y_encoded, encoded)
    expect_identical(predict(fit, x), expected)
    expect_identical(predict(fit, x, type = "class"), expected)
    expect_equal(dim(probability), c(32L, 2L))
    expect_identical(colnames(probability), labels)
    expect_equal(unname(probability[, 1L]), 1 - positive_probability)
    expect_equal(unname(probability[, 2L]), positive_probability)
    expect_equal(unname(rowSums(probability)), rep(1, nrow(x)))
    expect_identical(fit$packed_trees, reference$packed_trees)
    expect_equal(importance(fit), importance(reference))
    expect_equal(fit$oob_error, reference$oob_error)
  }
})

test_that("tree and OOB controls use the public API", {
  x <- cbind(signal = seq_len(24L), noise = cos(seq_len(24L)))
  for (y in list(as.numeric(x[, "signal"]), factor(x[, "signal"] > 12L))) {
    fit <- small_forest(x, y, num.trees = 4L, oob.error = FALSE)
    positional <- lightRF(x, y, 4L, sample_size = 16L, min_leaf = 1L,
      max_depth = 3L, seed = 8471L, num.threads = 1L,
      gd_args = list(n_hybrid = 1000L), oob.error = FALSE)
    expect_equal(fit$n_trees, 4L)
    expect_equal(length(fit$packed_trees), 4L)
    expect_false(fit$oob_enabled)
    expect_null(fit$oob_predictions)
    expect_identical(predict(positional, x), predict(fit, x))
    expect_identical(predict(positional), predict(fit))
  }
  for (arguments in list(list(n_trees = 2L), list(task = "classification"))) {
    expect_error(do.call(lightRF, c(list(x = x, y = seq_len(24L)), arguments)),
      "unused argument")
  }
})

test_that("factor predictions retain one-observation and one-tree shapes", {
  x <- cbind(signal = seq(-2, 2, length.out = 24L), noise = sin(seq_len(24L)))
  y <- factor(ifelse(x[, "signal"] > 0, "yes", "no"), levels = c("no", "yes"))
  for (n_trees in c(1L, 3L)) {
    fit <- small_forest(x, y, num.trees = n_trees)
    for (rows in list(1L, seq_len(nrow(x)))) {
      newdata <- x[rows, , drop = FALSE]
      individual <- predict(fit, newdata, predict.all = TRUE)
      expect_true(is.matrix(individual))
      expect_equal(dim(individual), c(length(rows), n_trees))
      expect_true(all(individual %in% levels(y)))
      expect_identical(predict(fit, newdata, predict.all = TRUE, type = "class"), individual)
      expect_identical(predict(fit, newdata, predict.all = TRUE, type = "prob"), individual)
      expect_s3_class(predict(fit, newdata), "factor")
      expect_identical(levels(predict(fit, newdata)), levels(y))
      expect_equal(length(predict(fit, newdata)), length(rows))
      expect_equal(dim(predict(fit, newdata, type = "prob")), c(length(rows), 2L))
    }
  }
})

test_that("ordered binary responses retain labels and usable OOB errors", {
  x <- seq_len(24L)
  y <- ordered(ifelse(x > 12L, "high", "low"), levels = c("low", "high"))
  fit <- small_forest(x, y, importance = "permutation")
  reference <- small_forest(x, factor(y, ordered = FALSE), importance = "permutation")
  expect_identical(fit$y, y)
  expect_identical(levels(predict(fit, x)), levels(y))
  expect_equal(fit$oob_error, reference$oob_error)
  expect_equal(importance(fit), importance(reference))
  expect_identical(colnames(predict(fit, type = "prob")), levels(y))
})

test_that("factor OOB summaries agree with independently masked tree votes", {
  x <- seq_len(24L)
  y <- factor(ifelse(x > 12L, "case", "control"), levels = c("control", "case"))
  fit <- small_forest(x, y, num.trees = 1L, sample_size = 12L, replace = FALSE)
  per_tree <- predict(fit, x, predict.all = TRUE)
  absent <- vapply(fit$inbag, function(indices) {
    tabulate(indices, nbins = length(y)) == 0L
  }, logical(length(y)))
  counts <- rowSums(absent)
  covered <- counts > 0L
  probability <- rowSums((per_tree == levels(y)[2L]) * absent) / counts
  probability[!covered] <- NA_real_
  expected <- factor(levels(y)[as.integer(probability >= 0.5) + 1L], levels = levels(y))

  expect_equal(fit$oob_counts, counts)
  expect_identical(fit$oob_predictions, expected)
  expect_identical(predict(fit), expected)
  expect_identical(predict(fit, type = "class"), expected)
  expect_equal(sum(is.na(expected)), 12L)
  expect_equal(fit$oob_error, mean(expected[covered] != y[covered]))
  expect_equal(fit$oob_confusion, table(actual = y[covered], predicted = expected[covered]))
  expected_probability <- cbind(1 - probability, probability)
  colnames(expected_probability) <- levels(y)
  expect_equal(predict(fit, type = "prob"), expected_probability)
  expect_equal(fit$oob_votes, expected_probability)

  for (storage in c("indices", "lazy_counts")) {
    uncached <- small_forest(x, y, num.trees = 1L, sample_size = 12L, replace = FALSE,
      oob.error = FALSE, store_inbag_indices = storage == "indices",
      store_inbag_counts = storage == "lazy_counts")
    expect_null(uncached$oob_predictions)
    expect_identical(predict(uncached), expected)
    expect_equal(predict(uncached, type = "prob"), expected_probability)
  }

  uncovered <- small_forest(x, y, sample_size = length(y), replace = FALSE)
  expect_true(all(is.na(predict(uncovered))))
  expect_identical(levels(predict(uncovered)), levels(y))
  expect_true(all(is.na(predict(uncovered, type = "prob"))))
  expect_identical(colnames(predict(uncovered, type = "prob")), levels(y))
  expect_true(is.na(uncovered$oob_error))
  expect_equal(as.integer(uncovered$oob_confusion), rep(0L, 4L))
  expect_identical(dimnames(uncovered$oob_confusion),
    list(actual = levels(y), predicted = levels(y)))
})

test_that("factor diagnostics survive serialization, sorting choices, and threads", {
  x <- cbind(signal = rep(-3:4, each = 4L), tied = rep(0:3, 8L))
  y <- factor(ifelse(x[, "signal"] > 0, "positive", "negative"))
  for (mode in c("impurity", "permutation")) {
    fit <- small_forest(x, y, importance = mode,
      store_inbag_indices = FALSE, store_inbag_counts = FALSE)
    alternate <- small_forest(x, y, importance = mode, num.threads = 2L,
      gd_args = list(n_hybrid = 1000L, presort = FALSE))
    restored <- unserialize(serialize(fit, NULL))
    expect_identical(predict(alternate, x), predict(fit, x))
    expect_equal(predict(alternate, type = "prob"), predict(fit, type = "prob"))
    expect_equal(importance(alternate), importance(fit))
    expect_identical(predict(restored, x), predict(fit, x))
    expect_identical(predict(restored), predict(fit))
    expect_equal(predict(restored, type = "prob"), predict(fit, type = "prob"))
    expect_equal(importance(restored), importance(fit))
  }
})

test_that("unsupported response types and invalid factor classes fail clearly", {
  x <- seq_len(12L)
  valid <- factor(rep(c("a", "b"), 6L))
  for (y in list(as.character(valid), rep(c(TRUE, FALSE), 6L),
    matrix(rep(0:1, 6L), ncol = 1L), as.list(rep(0:1, 6L)))) {
    expect_error(small_forest(x, y), "y|response|numeric|factor")
  }
  expect_error(small_forest(x, factor(rep(c("a", "b", "c"), 4L))), "binary|two|2")
  missing <- valid
  missing[1L] <- NA
  expect_error(small_forest(x, missing), "NA|missing")
})
