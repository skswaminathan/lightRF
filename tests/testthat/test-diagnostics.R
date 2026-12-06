# Copyright (C) 2026 Shreyas Swaminathan
# SPDX-License-Identifier: GPL-3.0-only

for (shape in c("vector", "one_column", "multiple_columns")) {
  test_that(paste(shape, "OOB summaries match independently masked predictions"), {
    signal <- seq(-2, 2, length.out = 24L)
    x <- switch(shape,
      vector = signal,
      one_column = cbind(signal = signal),
      multiple_columns = cbind(signal = signal, noise = cos(seq_along(signal)))
    )
    for (task in c("regression", "classification")) {
      y <- if (task == "regression") signal^2 + signal else factor(signal > 0.2)
      fit <- small_forest(x, y)
      expected <- manual_oob(fit, x)
      covered <- expected$counts > 0L
      expect_true(fit$oob_enabled)
      expect_equal(fit$importance_mode, "none")
      expect_null(fit$variable_importance)
      expect_equal(fit$oob_counts, expected$counts)
      if (task == "regression") {
        mse <- mean((expected$means[covered] - y[covered])^2)
        expect_equal(fit$oob_predictions, expected$means)
        expect_equal(fit$oob_error, mse)
        expect_equal(fit$oob_mse, mse)
        expect_equal(fit$oob_rmse, sqrt(mse))
        expect_equal(fit$oob_r_squared,
          1 - sum((expected$means[covered] - y[covered])^2) /
            sum((y[covered] - mean(y[covered]))^2))
      } else {
        classes <- factor(levels(y)[as.integer(expected$means >= 0.5) + 1L], levels = levels(y))
        probability <- cbind(1 - expected$means, expected$means)
        colnames(probability) <- levels(y)
        expect_equal(fit$oob_votes, probability)
        expect_equal(fit$oob_predictions, classes)
        expect_equal(fit$oob_error, mean(classes[covered] != y[covered]))
        expect_equal(fit$oob_confusion, table(
          actual = y[covered], predicted = classes[covered]
        ))
        expect_equal(predict(fit, type = "prob"), probability)
        expect_equal(predict(fit, type = "class"), classes)
      }
      expect_equal(predict(fit), fit$oob_predictions)
    }
  })
}

test_that("impurity importance records actual split loss reduction", {
  x <- cbind(constant = 1, signal = rep(c(-1, 1), each = 6L))
  for (task in c("regression", "classification")) {
    y <- if (task == "regression") 3 * x[, "signal"] else
      factor(x[, "signal"] > 0)
    fit <- small_forest(x, y, num.trees = 2L, sample_size = 12L,
      replace = FALSE, max_depth = 1L, mtry = 2L, oob.error = FALSE,
      importance = "impurity")
    numeric_y <- if (is.factor(y)) as.integer(y) - 1L else y
    expected <- sum((numeric_y - mean(numeric_y))^2) * if (task == "classification") 2 else 1
    expect_equal(importance(fit), c(constant = 0, signal = expected))
    expect_equal(fit$importance_mode, "impurity")
  }
})

test_that("permutation importance distinguishes signal from unused predictors", {
  signal <- rep(c(-1, 1), 32L)
  x <- cbind(signal = signal, noise = sin(seq_along(signal)), constant = 1)
  for (task in c("regression", "classification")) {
    y <- if (task == "regression") 10 * signal else factor(signal > 0)
    fit <- small_forest(x, y, num.trees = 12L, max_depth = 1L,
      mtry = 3L, importance = "permutation")
    scores <- importance(fit)
    expect_equal(names(scores), colnames(x))
    expect_gt(scores[["signal"]], 0)
    expect_equal(scores[["noise"]], 0)
    expect_equal(scores[["constant"]], 0)
  }
})

test_that("importance dispatches through its public S3 accessor", {
  x <- cbind(signal = seq_len(16L), noise = sin(seq_len(16L)))
  fit <- small_forest(x, as.numeric(x[, "signal"]), importance = "impurity")
  expect_true(is.function(getS3method("importance", "lightRF")))
  expect_equal(importance(x = fit), fit$variable_importance)
  expect_equal(names(importance(fit)), colnames(x))

  subclass <- fit
  class(subclass) <- c("derived_lightRF", "lightRF")
  expect_equal(importance(subclass), importance(fit))
  expect_error(importance(list()), "applicable method")
  expect_error(importance(fit, scale = TRUE))
  expect_error(importance(fit, unsupported = TRUE))
  unrequested <- small_forest(x, as.numeric(x[, "signal"]))
  expect_error(importance(unrequested), "importance")
})

test_that("cached diagnostics survive storage choices and serialization", {
  x <- cbind(signal = seq_len(24L), noise = cos(seq_len(24L)))
  y <- as.numeric(x[, "signal"] > 12L)
  reference <- small_forest(x, y, importance = "permutation")
  for (keep_indices in c(FALSE, TRUE)) {
    for (keep_counts in c(FALSE, TRUE)) {
      fit <- small_forest(x, y, importance = "permutation",
        store_inbag_indices = keep_indices, store_inbag_counts = keep_counts)
      expect_equal(is.null(fit$inbag), !keep_indices)
      expect_equal(is.null(fit$inbag_counts), !keep_counts)
      expect_equal(fit$oob_counts, reference$oob_counts)
      expect_equal(predict(fit), reference$oob_predictions)
      expect_equal(importance(fit), reference$variable_importance)
    }
  }
  fit <- small_forest(x, y, importance = "permutation",
    store_inbag_indices = FALSE, store_inbag_counts = FALSE)
  saved <- tempfile(fileext = ".rds")
  on.exit(unlink(saved), add = TRUE)
  saveRDS(fit, saved)
  restored <- readRDS(saved)
  expect_equal(predict(restored, x), predict(fit, x))
  expect_equal(importance(restored), reference$variable_importance)
  expect_equal(predict(restored), reference$oob_predictions)

  no_oob <- small_forest(x, y, oob.error = FALSE, importance = "permutation",
    store_inbag_indices = FALSE, store_inbag_counts = FALSE)
  expect_false(no_oob$oob_enabled)
  for (field in c("oob_predictions", "oob_counts", "oob_error", "oob_mse",
    "oob_rmse", "oob_r_squared", "oob_votes", "oob_confusion")) {
    expect_null(no_oob[[field]])
  }
  expect_equal(no_oob$variable_importance, reference$variable_importance)
})

test_that("predict recomputes uncached OOB predictions from retained native inputs", {
  signal <- seq(-2, 2, length.out = 24L)
  x <- cbind(signal = signal, noise = sin(seq_along(signal)))
  for (task in c("regression", "classification")) {
    y <- if (task == "regression") signal^2 + signal else factor(signal > 0)
    reference <- small_forest(x, y)
    expected <- manual_oob(reference, x)
    for (storage in c("indices", "lazy_counts")) {
      fit <- small_forest(x, y, oob.error = FALSE,
        store_inbag_indices = storage == "indices",
        store_inbag_counts = storage == "lazy_counts")
      expect_null(fit$oob_predictions)
      if (task == "classification") {
        classes <- factor(levels(y)[as.integer(expected$means >= 0.5) + 1L], levels = levels(y))
        probability <- cbind(1 - expected$means, expected$means)
        colnames(probability) <- levels(y)
        expect_equal(predict(fit), classes)
        expect_equal(predict(fit, type = "class"), classes)
        expect_equal(predict(fit, type = "prob"), probability)
      } else {
        expect_equal(predict(fit), expected$means)
      }
      expect_equal(predict(fit, newdata = NULL, num.threads = 2L),
        reference$oob_predictions)
    }
  }
})

test_that("OOB prediction reports unsupported requests and unavailable retained data", {
  x <- seq_len(16L)
  y <- as.numeric(x)
  cached <- small_forest(x, y)
  cached$X <- cached$y <- cached$inbag <- cached$inbag_counts <- NULL
  expect_equal(predict(cached), cached$oob_predictions)
  expect_equal(predict(cached, predict.all = FALSE), cached$oob_predictions)
  expect_error(predict(cached, predict.all = TRUE), "predict.all|OOB")
  expect_error(predict(cached, type = "prob"), "classification")
  expect_error(predict(cached, type = "class"), "classification")

  missing_inbag <- small_forest(x, y, oob.error = FALSE,
    store_inbag_indices = FALSE, store_inbag_counts = FALSE)
  expect_error(predict(missing_inbag), "training data|in-bag")
  retained <- small_forest(x, y, oob.error = FALSE)
  for (field in c("X", "y")) {
    missing_training <- retained
    missing_training[[field]] <- NULL
    expect_error(predict(missing_training), "training data")
  }
  expect_error(predict(retained, predict.all = TRUE), "predict.all|OOB")
})

test_that("OOB diagnostics handle missing coverage and constant responses", {
  x <- seq_len(12L)
  fit <- small_forest(x, as.numeric(x), sample_size = 12L, replace = FALSE,
    importance = "permutation")
  expect_equal(fit$oob_counts, integer(12L))
  expect_true(all(is.na(fit$oob_predictions)))
  expect_true(all(is.na(predict(fit))))
  expect_true(is.na(fit$oob_error))
  expect_true(all(is.na(fit$variable_importance)))
  partial <- small_forest(x, as.numeric(x), num.trees = 1L, sample_size = 6L,
    replace = FALSE)
  expect_equal(sum(partial$oob_counts == 0L), 6L)
  expect_equal(sum(is.na(partial$oob_predictions)), 6L)
  expect_equal(partial$oob_error, mean((partial$oob_predictions - x)^2, na.rm = TRUE))
  constant <- small_forest(x, rep(3, 12L), importance = "impurity")
  expect_equal(constant$oob_error, 0)
  expect_true(is.na(constant$oob_r_squared))
  expect_equal(unname(constant$variable_importance), 0)
})
