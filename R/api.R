# ------------------------------------------------------------------------------
# This file is part of lightRF.
# Copyright (C) 2026 Shreyas Swaminathan
# SPDX-License-Identifier: GPL-3.0-only
# Licensed under GNU GPL version 3. See LICENSE.md for the full license.
# ------------------------------------------------------------------------------

# Public entry point. All fitting and prediction is delegated to the installed
# native library; this package never compiles at runtime or selects an R engine.
lightRF <- function(x, y, num.trees = 100L, sample_size = NULL, replace = TRUE,
                   max_depth = NULL, min_leaf = NULL, min_improvement = 1e-6,
                   mtry = NULL, gd_args = list(), seed = NULL,
                   store_inbag_indices = TRUE, store_inbag_counts = FALSE,
                   num.threads = NULL, oob.error = TRUE,
                   importance = c("none", "impurity", "permutation")) {
  fit <- .lightRF_fit(
    X = x, y = y, n_trees = num.trees, sample_size = sample_size,
    replace = replace, max_depth = max_depth, min_leaf = min_leaf,
    min_improvement = min_improvement, mtry = mtry, gd_args = gd_args,
    seed = seed, store_inbag_indices = store_inbag_indices,
    store_inbag_counts = store_inbag_counts,
    num.threads = num.threads, oob = oob.error, importance = importance
  )
  fit$call <- match.call()
  fit
}

.lightRF_validate_gd_args <- function(gd_args) {
  if (!is.list(gd_args)) stop("gd_args must be a named list.", call. = FALSE)
  if (!length(gd_args)) {
    return(gd_args)
  }
  keys <- names(gd_args)
  if (is.null(keys) || anyNA(keys) || any(!nzchar(keys)) || anyDuplicated(keys)) {
    stop("gd_args must have unique, non-empty names.", call. = FALSE)
  }
  supported <- c(
    "h_base", "eta", "tol",
    "max_iter", "max_step", "n_starts", "n_hybrid", "presort"
  )
  unknown <- setdiff(keys, supported)
  if (length(unknown)) {
    stop(sprintf(
      "Unsupported gd_args: %s. See ?lightRF for the available split-search controls.",
      paste(unknown, collapse = ", ")
    ), call. = FALSE)
  }
  gd_args
}

gradient_num_threads <- function(num.threads = NULL) {
  value <- num.threads
  if (is.null(value)) {
    value <- Sys.getenv(
      "R_LIGHTRF_NUM_THREADS",
      getOption("lightRF.num.threads", getOption("Ncpus", 2L))
    )
  }
  n <- normalize_nonnegative_integer(value, "num.threads")
  if (n == 0L) gradient_available_cores() else n
}

.gradient_forest_packed_trees <- function(object) {
  if (is.null(object$packed_trees) || !length(object$packed_trees)) {
    stop("The forest does not contain native packed trees.", call. = FALSE)
  }
  object$packed_trees
}

coerce_newdata_for_forest <- function(newdata, object) {
  has_names <- !is.null(colnames(newdata)) || is.data.frame(newdata)
  X <- as_numeric_matrix(newdata, arg_name = "newdata")
  if (has_names) {
    missing <- setdiff(object$feature_names, colnames(X))
    if (length(missing)) {
      stop(sprintf("newdata is missing features: %s.", paste(missing, collapse = ", ")),
        call. = FALSE
      )
    }
    X <- X[, object$feature_names, drop = FALSE]
  }
  if (ncol(X) != object$p) {
    stop(sprintf("newdata has %d columns, but forest expects %d.", ncol(X), object$p),
      call. = FALSE
    )
  }
  X
}

.gradient_forest_diagnostics <- function(object, samples, oob, permutation, seed, num_threads) {
  cpp_gradient_forest_diagnostics(
    X = object$X, y = if (is.null(object$y_encoded)) object$y else object$y_encoded,
    trees = .gradient_forest_packed_trees(object),
    inbag = samples, classification = gradient_is_binary_classification(object$task),
    oob = oob, permutation = permutation, seed = seed, num_threads = num_threads
  )
}

.lightRF_oob_predict <- function(object, type, num.threads) {
  type <- forest_prediction_type(object, type)
  num_threads <- gradient_num_threads(num.threads)
  if (!is.null(object$oob_predictions)) {
    return(if (identical(type, "prob")) object$oob_votes else object$oob_predictions)
  }
  if (is.null(object$X) || is.null(object$y) ||
    (is.null(object$inbag) && is.null(object$inbag_counts))) {
    stop("Uncached OOB predictions require training data and in-bag information.", call. = FALSE)
  }
  samples <- object$inbag
  if (is.null(samples)) {
    samples <- unclass(object$inbag_counts)
  }
  pred <- .gradient_forest_diagnostics(object, samples, TRUE, FALSE, 1L, num_threads)$predictions
  .lightRF_format_prediction(object, pred, type)
}

packed_tree_split_features <- function(packed_tree) {
  as.integer(packed_tree$feature[!as.logical(packed_tree$is_leaf)])
}
