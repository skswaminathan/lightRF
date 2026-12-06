# Copyright (C) 2026 Shreyas Swaminathan
# SPDX-License-Identifier: GPL-3.0-only

test_that("one observed class gives constant leaf trees and labelled predictions", {
  x <- cbind(signal = seq_len(24L), noise = cos(seq_len(24L)))
  for (ordered_response in c(FALSE, TRUE)) {
    for (class_levels in list("control", c("control", "case"), c("case", "control"))) {
      for (observed in class_levels) {
        y <- factor(rep(observed, nrow(x)), levels = class_levels,
          ordered = ordered_response)
        for (num_trees in c(1L, 3L)) {
          fit <- small_forest(x, y, num.trees = num_trees)
          expect_identical(fit$task, "binary_classification")
          expect_identical(fit$classes, class_levels)
          expect_identical(fit$y, y)
          expect_equal(fit$y_encoded, rep(match(observed, class_levels) - 1, nrow(x)))
          expect_length(fit$packed_trees, num_trees)
          expect_true(all(vapply(fit$packed_trees, function(tree) {
            length(tree$is_leaf) == 1L && isTRUE(as.logical(tree$is_leaf[1L]))
          }, logical(1L))))
          for (rows in list(1L, seq_len(nrow(x)))) {
            newdata <- x[rows, , drop = FALSE]
            expected <- factor(rep(observed, length(rows)), levels = class_levels)
            expect_identical(predict(fit, newdata), expected)
            expect_identical(predict(fit, newdata, type = "class"), expected)
            probability <- predict(fit, newdata, type = "prob")
            expect_equal(dim(probability), c(length(rows), length(class_levels)))
            expect_identical(colnames(probability), class_levels)
            expect_equal(unname(probability[, observed]), rep(1, length(rows)))
            expect_equal(unname(rowSums(probability)), rep(1, length(rows)))
            for (type in c("response", "class", "prob")) {
              individual <- predict(fit, newdata, type = type, predict.all = TRUE)
              expect_equal(dim(individual), c(length(rows), num_trees))
              expect_true(all(individual == observed))
            }
          }
        }
      }
    }
  }
})

test_that("single-class OOB predictions retain uncovered rows and declared levels", {
  x <- cbind(signal = seq_len(24L), noise = sin(seq_len(24L)))
  for (class_levels in list("case", c("control", "case"), c("case", "control"))) {
    for (observed in class_levels) {
      y <- ordered(rep(observed, nrow(x)), levels = class_levels)
      fit <- small_forest(x, y, num.trees = 1L, sample_size = 12L, replace = FALSE)
      covered <- tabulate(fit$inbag[[1L]], nbins = nrow(x)) == 0L
      expected <- factor(ifelse(covered, observed, NA_character_), levels = class_levels)
      expected_probability <- matrix(0, nrow(x), length(class_levels),
        dimnames = list(NULL, class_levels))
      expected_probability[, observed] <- 1
      expected_probability[!covered, ] <- NA_real_

      expect_equal(sum(covered), 12L)
      expect_equal(fit$oob_counts, as.numeric(covered))
      expect_equal(fit$oob_error, 0)
      expect_identical(fit$oob_predictions, expected)
      expect_equal(fit$oob_votes, expected_probability)
      expect_identical(predict(fit), expected)
      expect_identical(predict(fit, type = "class"), expected)
      expect_equal(predict(fit, type = "prob"), expected_probability)
      expect_equal(fit$oob_confusion,
        table(actual = y[covered], predicted = expected[covered]))

      for (storage in c("indices", "lazy_counts")) {
        uncached <- small_forest(x, y, num.trees = 1L, sample_size = 12L,
          replace = FALSE, oob.error = FALSE,
          store_inbag_indices = storage == "indices",
          store_inbag_counts = storage == "lazy_counts")
        expect_null(uncached$oob_predictions)
        expect_identical(predict(uncached), expected)
        expect_equal(predict(uncached, type = "prob"), expected_probability)
      }

      uncovered <- small_forest(x, y, sample_size = nrow(x), replace = FALSE)
      expect_true(all(is.na(predict(uncovered))))
      expect_identical(levels(predict(uncovered)), class_levels)
      expect_equal(dim(predict(uncovered, type = "prob")), c(nrow(x), length(class_levels)))
      expect_true(all(is.na(predict(uncovered, type = "prob"))))
      expect_identical(colnames(predict(uncovered, type = "prob")), class_levels)
      expect_true(is.na(uncovered$oob_error))
      expect_equal(as.integer(uncovered$oob_confusion), rep(0L, length(class_levels)^2L))
    }
  }
})

test_that("single-class forests have zero importance", {
  x <- cbind(signal = seq_len(24L), noise = cos(seq_len(24L)))
  for (y in list(factor(rep("case", nrow(x))),
    factor(rep("case", nrow(x)), levels = c("control", "case")),
    factor(rep("case", nrow(x)), levels = c("case", "control")))) {
    for (mode in c("impurity", "permutation")) {
      fit <- small_forest(x, y, importance = mode, sample_size = 12L, replace = FALSE)
      expect_equal(importance(fit), setNames(c(0, 0), colnames(x)))
      expect_equal(fit$oob_error, 0)
    }
  }
})

test_that("observed classes determine support when a factor has unused extra levels", {
  x <- cbind(signal = seq_len(24L), noise = sin(seq_len(24L)))
  for (ordered_response in c(FALSE, TRUE)) {
    for (values in list(rep("case", nrow(x)), rep(c("case", "control"), 12L))) {
      y <- factor(values, levels = c("unused_first", "case", "unused_middle", "control"),
        ordered = ordered_response)
      fit <- small_forest(x, y)
      reference <- small_forest(x, droplevels(y))
      expect_identical(fit$classes, levels(droplevels(y)))
      expect_identical(fit$y, droplevels(y))
      expect_identical(fit$packed_trees, reference$packed_trees)
      expect_identical(predict(fit, x), predict(reference, x))
      expect_equal(predict(fit, x, type = "prob"), predict(reference, x, type = "prob"))
      expect_equal(predict(fit, type = "prob"), predict(reference, type = "prob"))
    }
    multiclass <- factor(rep(c("a", "b", "c"), 8L),
      levels = c("a", "unused", "b", "c"), ordered = ordered_response)
    expect_error(small_forest(x, multiclass), "binary|two|2")
  }
})
