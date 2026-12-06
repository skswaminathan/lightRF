# ------------------------------------------------------------------------------
# This file is part of lightRF.
# Copyright (C) 2026 Shreyas Swaminathan
# SPDX-License-Identifier: GPL-3.0-only
# Licensed under GNU GPL version 3. See LICENSE.md for the full license.
# ------------------------------------------------------------------------------

# Thin R interfaces to the required compiled forest implementation.
.lightRF_fit <- function(
    X, y, n_trees = 100L, sample_size = NULL, replace = TRUE,
    max_depth = NULL, min_leaf = NULL, min_improvement = 1e-6,
    mtry = NULL, gd_args = list(), seed = NULL,
    store_inbag_indices = TRUE, store_inbag_counts = FALSE,
    num.threads = NULL, oob = TRUE,
    importance = c("none", "impurity", "permutation")) {
  gd_args <- .lightRF_validate_gd_args(gd_args)
  response <- .lightRF_prepare_response(y)
  task <- response$task
  y <- response$encoded
  importance <- match.arg(importance)
  oob <- gradient_logical_flag(oob, "oob.error")
  replace <- gradient_logical_flag(replace, "replace")
  store_inbag_indices <- gradient_logical_flag(store_inbag_indices, "store_inbag_indices")
  store_inbag_counts <- gradient_logical_flag(store_inbag_counts, "store_inbag_counts")
  max_depth <- gradient_max_depth(max_depth)
  min_leaf <- gradient_min_leaf(min_leaf, task)
  min_improvement <- gradient_min_improvement(min_improvement)
  num_threads <- gradient_num_threads(num.threads)
  X <- as_numeric_matrix(X)
  n <- nrow(X)
  p <- ncol(X)
  if (length(y) != n) stop("length(y) must equal nrow(X).", call. = FALSE)
  if (anyNA(y) || any(!is.finite(y))) {
    stop("y must contain only finite, non-missing values.", call. = FALSE)
  }
  n_trees <- normalize_positive_integer(n_trees, "num.trees")
  sample_size <- normalize_positive_integer(if (is.null(sample_size)) n else sample_size, "sample_size")
  if (!replace && sample_size > n) {
    stop("sample_size cannot exceed n when replace = FALSE.", call. = FALSE)
  }
  if (is.null(mtry)) mtry <- gradient_default_mtry(p, task)
  mtry <- min(normalize_positive_integer(mtry, "mtry"), p)
  response_scale <- gradient_response_scale(y, task)
  arg <- function(name, default) .gradient_split_arg(gd_args, name, default)
  h_base <- normalize_positive_integer(arg("h_base", 25L), "h_base")
  n_hybrid <- normalize_nonnegative_integer(arg("n_hybrid", 0L), "n_hybrid")
  presort <- gradient_logical_flag(arg("presort", TRUE), "gd_args$presort")
  if (!is.null(seed)) set.seed(seed)

  native <- cpp_fit_gradient_forest_multidim(
    X = X, y = y, n_trees = n_trees, sample_size = sample_size,
    replace = replace, max_depth = as.numeric(max_depth), min_leaf = min_leaf,
    min_improvement = min_improvement, mtry = mtry,
    classification = gradient_is_binary_classification(task),
    h_base = h_base, tol = as.numeric(arg("tol", 1e-8)),
    max_iter = normalize_positive_integer(arg("max_iter", 40L), "max_iter"),
    max_step = if (is.null(gd_args$max_step)) {
      NA_integer_
    } else {
      normalize_positive_integer(gd_args$max_step, "max_step")
    },
    n_starts = normalize_positive_integer(arg("n_starts", 1L), "n_starts"),
    eta = normalize_eta(gd_args[["eta"]]),
    response_scale = response_scale, num_threads = num_threads,
    store_inbag_indices = store_inbag_indices || store_inbag_counts,
    n_hybrid = n_hybrid,
    presort_features = presort, collect_impurity = importance == "impurity",
    compute_oob = oob, permutation_importance = importance == "permutation",
    diagnostic_seed = if (is.null(seed)) 1L else as.integer(seed)
  )
  fit <- structure(list(
    call = match.call(), packed_trees = native$packed_trees,
    inbag = if (store_inbag_indices) native$inbag else NULL,
    inbag_counts = if (store_inbag_counts) gradient_forest_lazy_inbag_counts(native$inbag, n) else NULL,
    tree_depths = native$tree_depths, tree_node_counts = native$tree_node_counts,
    tree_leaf_counts = native$tree_leaf_counts, tree_leaf_depth_sums = native$tree_leaf_depth_sums,
    fit_engine = "cpp_forest", split_ordering = if (presort) "presort" else "node_sort",
    n_trees = n_trees, X = X, y = response$original,
    classes = response$classes, y_encoded = if (is.null(response$classes)) NULL else y,
    sample_size = sample_size, replace = replace,
    max_depth = max_depth, min_leaf = min_leaf, min_improvement = min_improvement,
    n_hybrid = n_hybrid, mtry = mtry, task = task,
    response_scale = response_scale, num.threads = num_threads,
    feature_names = colnames(X), p = p, gd_args = gd_args, seed = seed,
    store_inbag_indices = store_inbag_indices, store_inbag_counts = store_inbag_counts
  ), class = "lightRF")
  .gradient_forest_finish(fit, oob, importance,
    impurity = native$variable_importance, diagnostics = native$diagnostics
  )
}
