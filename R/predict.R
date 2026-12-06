# ------------------------------------------------------------------------------
# This file is part of lightRF.
# Copyright (C) 2026 Shreyas Swaminathan
# SPDX-License-Identifier: GPL-3.0-only
# Licensed under GNU GPL version 3. See LICENSE.md for the full license.
# ------------------------------------------------------------------------------

.lightRF_format_prediction <- function(object, votes, type = "response") {
  if (is.null(object$classes)) {
    return(votes)
  }
  if (identical(type, "prob")) {
    # One-level factors are encoded as zero. The sole class has probability
    # one, while missing OOB votes must remain missing.
    probabilities <- if (length(object$classes) == 1L) {
      matrix(1 - votes, ncol = 1L)
    } else {
      cbind(1 - votes, votes)
    }
    colnames(probabilities) <- object$classes
    return(probabilities)
  }
  factor(object$classes[as.integer(votes >= 0.5) + 1L], levels = object$classes)
}

.lightRF_format_individual <- function(object, predictions) {
  if (is.null(object$classes)) {
    return(predictions)
  }
  matrix(object$classes[as.integer(predictions >= 0.5) + 1L],
    nrow = nrow(predictions), ncol = ncol(predictions),
    dimnames = dimnames(predictions)
  )
}

predict.lightRF <- function(object, newdata = NULL, predict.all = FALSE,
                           type = c("response", "prob", "class"),
                           num.threads = NULL, ...) {
  dots <- list(...)
  if (length(dots)) {
    stop("Additional prediction arguments in ... are not supported.", call. = FALSE)
  }
  type <- forest_prediction_type(object, type)
  predict.all <- gradient_logical_flag(predict.all, "predict.all")
  if (is.null(newdata)) {
    if (predict.all) {
      stop("OOB predictions require predict.all = FALSE; supply newdata for per-tree predictions.",
        call. = FALSE)
    }
    return(.lightRF_oob_predict(object, type, num.threads))
  }
  num_threads <- gradient_num_threads(num.threads)
  X_new <- coerce_newdata_for_forest(newdata, object)
  packed_trees <- .gradient_forest_packed_trees(object)
  if (!predict.all) {
    mean_pred <- cpp_predict_packed_forest_mean(X = X_new, trees = packed_trees, num_threads = num_threads)
    return(.lightRF_format_prediction(object, mean_pred, type))
  }
  predictions <- cpp_predict_packed_forest_all(X = X_new, trees = packed_trees, num_threads = num_threads)
  .lightRF_format_individual(object, predictions)
}
