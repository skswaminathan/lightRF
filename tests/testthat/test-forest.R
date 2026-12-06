# Copyright (C) 2026 Shreyas Swaminathan
# SPDX-License-Identifier: GPL-3.0-only

test_that("the installed package fits native regression and binary forests", {
  x <- cbind(signal = seq(-2, 2, length.out = 48L), noise = sin(seq_len(48L)))
  for (task in c("regression", "classification")) {
    y <- if (task == "regression") x[, "signal"]^2 else
      factor(x[, "signal"] > 0)
    fit <- small_forest(x, y, gd_args = list(n_hybrid = 0L))
    direct <- lightRF(
      x = x, y = y, num.trees = 8L, sample_size = 33L,
      min_leaf = 1L, max_depth = 3L, seed = 8471L,
      num.threads = 1L
    )
    expect_identical(class(fit), "lightRF")
    expect_identical(fit$fit_engine, "cpp_forest")
    expect_equal(predict(fit, x), predict(direct, x))
    expect_equal(predict(fit, x, predict.all = FALSE), predict(fit, x))
    per_tree <- predict(fit, x, predict.all = TRUE)
    expect_equal(dim(per_tree), c(48L, 8L))
    if (task == "regression") {
      expect_equal(predict(fit, x), rowMeans(per_tree))
    } else {
      expect_true(all(per_tree %in% levels(y)))
      votes <- rowMeans(per_tree == levels(y)[2L])
      probability <- cbind(1 - votes, votes)
      colnames(probability) <- levels(y)
      expect_equal(predict(fit, x, type = "prob"), probability)
      expect_equal(predict(fit, x, type = "class"),
        factor(levels(y)[as.integer(votes >= 0.5) + 1L], levels = levels(y)))
      expect_equal(predict(fit, x, predict.all = TRUE, type = "prob"), per_tree)
      expect_equal(predict(fit, x, predict.all = TRUE, type = "class"), per_tree)
    }
    expect_output(print(fit), "OOB")
    counts <- split_counts(fit)
    expect_setequal(counts$feature, colnames(x))
    expect_true(all(counts$split_count >= 0L))
  }
})

test_that("h_base sets the bandwidth and n_hybrid sets the exact-search cutoff", {
  x <- seq_len(128L)
  y <- sin(x / 4) + cos(x / 9)
  fit <- function(controls) {
    lightRF(x, y, num.trees = 3L, seed = 19L, gd_args = controls)
  }
  default <- fit(list())
  expect_identical(default$n_hybrid, 0L)
  expect_identical(fit(list(n_hybrid = 32L))$n_hybrid, 32L)
  expect_false("exact_node_size" %in% names(default))
  expect_identical(default$packed_trees, fit(list(h_base = 25L))$packed_trees)
  expect_false(identical(default$packed_trees, fit(list(h_base = 2L))$packed_trees))

  expect_error(fit(list(window_points = 2L)), "window_points")
  expect_error(fit(list(h_base = 2L, window_points = 2L)), "window_points")
  expect_error(fit(list(exact_node_size = 32L)), "exact_node_size")
  expect_error(fit(list(n_hybrid = 32L, exact_node_size = 32L)), "exact_node_size")
  expect_error(fit(list(h_base = 0L)), "h_base.*positive integer")
  expect_error(fit(list(h_base = 2.5)), "h_base.*positive integer")
  expect_error(fit(list(n_hybrid = -1L)), "n_hybrid.*non-negative integer")
  expect_error(fit(list(n_hybrid = 2.5)), "n_hybrid.*non-negative integer")
})

test_that("individual predictions preserve observation and tree dimensions", {
  x <- cbind(signal = seq(-2, 2, length.out = 16L), noise = sin(seq_len(16L)))
  for (task in c("regression", "classification")) {
    y <- if (task == "regression") x[, "signal"]^2 else
      factor(x[, "signal"] > 0)
    for (n_trees in c(1L, 3L)) {
      fit <- small_forest(x, y, num.trees = n_trees)
      for (rows in list(1L, seq_len(nrow(x)))) {
        newdata <- x[rows, , drop = FALSE]
        individual <- predict(fit, newdata, predict.all = TRUE)
        expect_true(is.matrix(individual))
        expect_equal(dim(individual), c(length(rows), n_trees))
        if (task == "classification") {
          expect_true(all(individual %in% levels(y)))
          votes <- rowMeans(individual == levels(y)[2L])
          probability <- cbind(1 - votes, votes)
          colnames(probability) <- levels(y)
          expect_equal(predict(fit, newdata, type = "prob"), probability)
          expected <- factor(levels(y)[as.integer(votes >= 0.5) + 1L], levels = levels(y))
        } else {
          expected <- rowMeans(individual)
        }
        expect_equal(predict(fit, newdata), expected)
      }
    }
  }
})

test_that("prediction rejects invalid flags and unsupported arguments", {
  x <- seq_len(12L)
  fit <- small_forest(x, as.numeric(x))
  for (flag in list(NA, NULL, logical(), c(TRUE, FALSE), 0L, 1, "TRUE")) {
    expect_error(predict(fit, x, predict.all = flag), "predict.all")
    expect_error(predict(fit, predict.all = flag), "predict.all")
  }
  expect_error(predict(fit, x, unsupported = TRUE))
  expect_error(predict(fit, unsupported = TRUE))
})

test_that("one public fitting and prediction interface handles all predictor shapes", {
  expect_setequal(getNamespaceExports("lightRF"),
    c("lightRF", "importance", "split_counts"))
  expect_true(is.function(getS3method("predict", "lightRF")))

  signal <- seq(-2, 2, length.out = 24L)
  inputs <- list(vector = signal, one_column = cbind(signal = signal),
    multiple_columns = cbind(signal = signal, noise = cos(seq_along(signal))))
  for (x in inputs) {
    fit <- small_forest(x, signal^2)
    expect_identical(class(fit), "lightRF")
    expect_identical(fit$fit_engine, "cpp_forest")
    expect_equal(predict(fit, x), rowMeans(predict(fit, x, predict.all = TRUE)))
    expect_equal(predict(fit), fit$oob_predictions)
    expect_equal(predict(fit, newdata = NULL), fit$oob_predictions)
    expect_equal(nrow(split_counts(fit)), NCOL(x))
  }

  vector_fit <- small_forest(signal, signal^2)
  column_fit <- small_forest(matrix(signal, ncol = 1L), signal^2)
  expect_equal(predict(vector_fit, signal), predict(column_fit, signal))
  expect_equal(predict(vector_fit), predict(column_fit))
})

test_that("seeded native fits agree across thread counts", {
  x <- cbind(signal = seq_len(40L), noise = cos(seq_len(40L)))
  y <- as.numeric(x[, "signal"] > 20L)
  serial <- small_forest(x, y, importance = "permutation")
  threaded <- small_forest(x, y, importance = "permutation", num.threads = 2L)
  expect_identical(serial$fit_engine, "cpp_forest")
  expect_identical(threaded$fit_engine, "cpp_forest")
  expect_equal(threaded$inbag, serial$inbag)
  expect_equal(predict(threaded, x, num.threads = 2L),
    predict(serial, x, num.threads = 1L))
  expect_equal(threaded$oob_predictions, serial$oob_predictions)
  expect_equal(threaded$variable_importance, serial$variable_importance)
})

test_that("native fitting ignores unrelated environment flags", {
  old <- Sys.getenv("GRADIENT_RF_USE_CPP", unset = NA_character_)
  on.exit({
    if (is.na(old)) Sys.unsetenv("GRADIENT_RF_USE_CPP") else
      Sys.setenv(GRADIENT_RF_USE_CPP = old)
  }, add = TRUE)
  Sys.setenv(GRADIENT_RF_USE_CPP = "false")
  fit <- small_forest(seq_len(16L), rep(c(-1, 1), each = 8L))
  expect_identical(fit$fit_engine, "cpp_forest")
  expect_true(all(is.finite(predict(fit, seq_len(16L)))))
})

test_that("prediction validates dimensions, types, and finite values", {
  x <- cbind(signal = seq_len(12L), noise = sin(seq_len(12L)))
  fit <- small_forest(x, as.numeric(x[, "signal"]))
  expect_equal(predict(fit, as.data.frame(x)), predict(fit, x))
  expect_equal(predict(fit, x[, 2:1]), predict(fit, x))
  expect_error(predict(fit, x[, 1L, drop = FALSE]), "columns|missing features")
  missing <- x
  missing[1L, 1L] <- NA_real_
  expect_error(predict(fit, missing), "NA/NaN")
  missing[1L, 1L] <- Inf
  expect_error(predict(fit, missing), "non-finite")
  expect_error(predict(fit, data.frame(signal = letters[1:12], noise = 1:12)),
    "Non-numeric")
  expect_error(small_forest(x, 1:11), "length\\(y\\)")
  expect_error(small_forest(x, factor(rep(0:2, 4L))), "binary|multiclass")
})

test_that("unsupported optimizer controls fail instead of selecting another engine", {
  for (control in list(list(store_history = TRUE), list(verbose = TRUE),
    list(seed = 19L), list(unknown_option = TRUE), list(h = 4L),
    list(eta_scale = 0.5), list(patience = 10L))) {
    expect_error(small_forest(seq_len(16L), rep(c(-1, 1), each = 8L),
      gd_args = control), "gd_args|native|supported|unknown")
  }
})
