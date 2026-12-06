# ------------------------------------------------------------------------------
# This file is part of lightRF.
# Copyright (C) 2026 Shreyas Swaminathan
# SPDX-License-Identifier: GPL-3.0-only
# Licensed under GNU GPL version 3. See LICENSE.md for the full license.
# ------------------------------------------------------------------------------

# Input validation and model metadata helpers. All model computation is native.

.gradient_split_arg <- function(args, name, default) {
  if (!is.null(args[[name]])) {
    args[[name]]
  } else {
    default
  }
}

normalize_positive_integer <- function(value, name) {
  out <- suppressWarnings(as.numeric(value))
  if (length(out) != 1L || is.na(out) || !is.finite(out) || out < 1 || out != floor(out) || out > .Machine$integer.max) {
    stop(sprintf("%s must be a single positive integer.", name), call. = FALSE)
  }
  as.integer(out)
}

normalize_nonnegative_integer <- function(value, name) {
  out <- suppressWarnings(as.numeric(value))
  if (length(out) != 1L || is.na(out) || !is.finite(out) || out < 0 || out != floor(out) || out > .Machine$integer.max) {
    stop(sprintf("%s must be a single non-negative integer.", name), call. = FALSE)
  }
  as.integer(out)
}

normalize_eta <- function(eta = NULL) {
  if (is.null(eta)) {
    return(NA_real_)
  }
  out <- suppressWarnings(as.numeric(eta))
  if (length(out) != 1L || is.na(out) || !is.finite(out) || out <= 0) {
    stop("eta must be NULL or a positive finite value.", call. = FALSE)
  }
  out
}

gradient_response_scale <- function(y, task = "regression") {
  if (gradient_is_binary_classification(task)) {
    return(1)
  }
  y <- as.numeric(y)
  center <- mean(y)
  response_scale <- sqrt(mean((y - center)^2))
  if (!is.finite(response_scale) || response_scale <= 0) {
    1
  } else {
    response_scale
  }
}

gradient_is_binary_classification <- function(task) {
  identical(task, "binary_classification")
}

.lightRF_prepare_response <- function(y) {
  if (!is.null(dim(y))) {
    stop("y must be a vector, not a matrix or array.", call. = FALSE)
  }
  if (is.factor(y)) {
    if (anyNA(y) || anyNA(levels(y))) {
      stop("y contains NA/NaN values.", call. = FALSE)
    }
    # Subsetting a factor can leave unused levels. Keep a supplied binary
    # vocabulary so one-class training folds retain both probability columns.
    # Larger vocabularies are reduced to the classes actually present.
    if (nlevels(y) > 2L) y <- droplevels(y)
    if (nlevels(y) > 2L) {
      stop(
        "lightRF supports at most two observed classes; multiclass classification is not supported.",
        call. = FALSE
      )
    }
    return(list(task = "binary_classification", encoded = as.numeric(as.integer(y) - 1L),
      original = y, classes = levels(y)))
  }
  if (!is.numeric(y) || is.complex(y)) {
    stop(
      "y must be a numeric vector for regression or a factor for classification. Use factor(y) for class labels.",
      call. = FALSE
    )
  }
  y <- as.numeric(y)
  list(task = "regression", encoded = y, original = y, classes = NULL)
}

gradient_default_mtry <- function(p, task) {
  p <- normalize_positive_integer(p, "p")
  if (gradient_is_binary_classification(task)) {
    return(max(1L, floor(sqrt(p))))
  }
  max(1L, floor(p / 3L))
}

gradient_max_depth <- function(max_depth = NULL) {
  if (is.null(max_depth)) {
    return(Inf)
  }
  if (length(max_depth) != 1L || !is.numeric(max_depth) || is.na(max_depth) || max_depth < 0 || (is.finite(max_depth) &&
    max_depth != floor(max_depth))) {
    stop("max_depth must be NULL or a single non-negative integer.", call. = FALSE)
  }
  if (is.infinite(max_depth)) {
    return(Inf)
  }
  if (!is.finite(max_depth)) {
    stop("max_depth must be NULL or a single non-negative integer.", call. = FALSE)
  }
  as.integer(max_depth)
}

gradient_min_leaf <- function(min_leaf = NULL, task = "regression") {
  if (is.null(min_leaf)) {
    return(if (gradient_is_binary_classification(task)) 1L else 5L)
  }
  if (length(min_leaf) != 1L || !is.numeric(min_leaf) || is.na(min_leaf) || !is.finite(min_leaf) ||
    min_leaf < 1 || min_leaf != floor(min_leaf)) {
    stop("min_leaf must be NULL or a single positive integer.", call. = FALSE)
  }
  as.integer(min_leaf)
}

gradient_min_improvement <- function(min_improvement = 1e-06) {
  if (is.null(min_improvement)) {
    return(1e-06)
  }
  if (length(min_improvement) != 1L || !is.numeric(min_improvement) || is.na(min_improvement) || !is.finite(min_improvement) ||
    min_improvement < 0) {
    stop("min_improvement must be NULL or a single non-negative finite value.", call. = FALSE)
  }
  as.numeric(min_improvement)
}

as_numeric_matrix <- function(X, arg_name = "X") {
  if (is.null(X)) {
    stop(sprintf("%s cannot be NULL.", arg_name), call. = FALSE)
  }
  if (is.vector(X) && !is.list(X)) {
    X <- matrix(X, ncol = 1L)
  }
  if (is.data.frame(X)) {
    ok <- vapply(X, function(col) is.numeric(col) || is.integer(col) || is.logical(col), logical(1))
    if (!all(ok)) {
      bad <- names(X)[!ok]
      stop(sprintf(
        "%s must contain only numeric/integer/logical columns. Non-numeric columns: %s.",
        arg_name, paste(bad, collapse = ", ")
      ), call. = FALSE)
    }
    X <- data.matrix(X)
  } else {
    X <- as.matrix(X)
  }
  if (!is.numeric(X) && !is.logical(X)) {
    stop(sprintf("%s must contain only numeric/integer/logical values.", arg_name), call. = FALSE)
  }
  storage.mode(X) <- "double"
  if (nrow(X) == 0L || ncol(X) == 0L) {
    stop(sprintf("%s must have at least one row and one column.", arg_name), call. = FALSE)
  }
  if (anyNA(X)) {
    stop(sprintf("%s contains NA/NaN values.", arg_name), call. = FALSE)
  }
  if (any(!is.finite(X))) {
    stop(sprintf("%s contains non-finite values.", arg_name), call. = FALSE)
  }
  if (is.null(colnames(X))) {
    colnames(X) <- paste0("x", seq_len(ncol(X)))
  }
  if (anyNA(colnames(X)) || any(!nzchar(colnames(X))) || anyDuplicated(colnames(X))) {
    stop(sprintf("%s must have unique, non-empty feature names.", arg_name), call. = FALSE)
  }
  X
}

gradient_forest_lazy_inbag_counts <- function(inbag, n_train) {
  if (is.null(inbag)) {
    return(NULL)
  }
  structure(inbag,
    class = c("gradient_forest_inbag_counts", "list"), n_train = as.integer(n_train),
    n_trees = length(inbag), representation = "sample_indices"
  )
}

forest_prediction_type <- function(object, type = c("response", "prob", "class")) {
  type <- match.arg(type)
  task <- object$task
  if (identical(type, "class")) {
    if (!gradient_is_binary_classification(task)) {
      stop("type = 'class' is only available for classification forests.", call. = FALSE)
    }
    return("response")
  }
  if (!gradient_is_binary_classification(task) && identical(type, "prob")) {
    stop("type = 'prob' is only available for classification forests.", call. = FALSE)
  }
  type
}

gradient_available_cores <- function() {
  n <- tryCatch(parallel::detectCores(logical = TRUE), error = function(e) NA_integer_)
  if (length(n) != 1L || is.na(n) || !is.finite(n) || n < 1L) {
    1L
  } else {
    as.integer(n)
  }
}

gradient_logical_flag <- function(value, name) {
  if (length(value) != 1L || !is.logical(value) || is.na(value)) {
    stop(sprintf("%s must be a single non-missing logical value.", name), call. = FALSE)
  }
  value
}

print.lightRF <- function(x, ...) {
  cat(sprintf("Gradient forest (%s), %d trees\n", x$task, x$n_trees))
  if (!is.null(x$oob_error)) {
    label <- if (gradient_is_binary_classification(x$task)) {
      "classification error"
    } else {
      "MSE"
    }
    cat(sprintf("OOB %s: %s (%d/%d observations covered)\n", label, format(x$oob_error), sum(x$oob_counts >
      0L), length(x$oob_counts)))
  }
  cat(sprintf("Importance: %s\n", x$importance_mode))
  invisible(x)
}
