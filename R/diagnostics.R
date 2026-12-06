# ------------------------------------------------------------------------------
# This file is part of lightRF.
# Copyright (C) 2026 Shreyas Swaminathan
# SPDX-License-Identifier: GPL-3.0-only
# Licensed under GNU GPL version 3. See LICENSE.md for the full license.
# ------------------------------------------------------------------------------

.gradient_forest_finish <- function(
    object, oob, importance, impurity, diagnostics) {
  object$oob_enabled <- oob
  object$importance_mode <- importance
  feature_names <- object$feature_names
  if (identical(importance, "impurity")) {
    if (is.null(impurity)) {
      stop("Native fitter did not return impurity importance.", call. = FALSE)
    }
    object$variable_importance <- setNames(impurity, feature_names)
  }
  if (!oob && !identical(importance, "permutation")) {
    return(object)
  }
  if (identical(importance, "permutation")) {
    object$variable_importance <- setNames(diagnostics$variable_importance, feature_names)
  }
  if (oob) {
    covered <- diagnostics$counts > 0L
    pred <- diagnostics$predictions
    object$oob_counts <- diagnostics$counts
    classification <- gradient_is_binary_classification(object$task)
    if (classification) {
      object$oob_votes <- .lightRF_format_prediction(object, pred, "prob")
      labels <- .lightRF_format_prediction(object, pred, "response")
      truth <- object$y_encoded
      object$oob_error <- if (any(covered)) {
        mean(as.integer(pred[covered] >= 0.5) != truth[covered])
      } else {
        NA_real_
      }
      object$oob_confusion <- table(
        actual = factor(object$y[covered], levels = object$classes),
        predicted = factor(labels[covered], levels = object$classes)
      )
      pred <- labels
    } else {
      mse <- if (any(covered)) {
        mean((pred[covered] - object$y[covered])^2)
      } else {
        NA_real_
      }
      object$oob_error <- object$oob_mse <- mse
      object$oob_rmse <- sqrt(mse)
      truth <- object$y[covered]
      variance <- if (length(truth)) {
        mean((truth - mean(truth))^2)
      } else {
        NA_real_
      }
      object$oob_r_squared <- if (is.finite(variance) && variance > 0) {
        1 - mse / variance
      } else {
        NA_real_
      }
    }
    object$oob_predictions <- pred
  }
  object
}

split_counts <- function(forest) {
  if (!inherits(forest, "lightRF")) {
    stop("forest must be a lightRF object.", call. = FALSE)
  }
  used <- unlist(lapply(forest$packed_trees, packed_tree_split_features))
  counts <- integer(forest$p)
  if (length(used) > 0L) {
    tab <- table(used)
    counts[as.integer(names(tab))] <- as.integer(tab)
  }
  data.frame(feature = forest$feature_names, split_count = counts, stringsAsFactors = FALSE)[order(-counts), ]
}
