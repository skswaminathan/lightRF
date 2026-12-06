/*-------------------------------------------------------------------------------
 This file is part of lightRF.
 Copyright (C) 2026 Shreyas Swaminathan
 SPDX-License-Identifier: GPL-3.0-only
 Licensed under GNU GPL version 3. See LICENSE.md for the full license.
-------------------------------------------------------------------------------*/

#include <Rcpp.h>

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <limits>
#include <vector>

#include "gradient_core.h"

using namespace Rcpp;

namespace {

gradient_rf::SplitSearchConfig make_split_config(int min_leaf,
                                                 int h_base,
                                                 double tol,
                                                 int max_iter,
                                                 int max_step,
                                                 int n_starts,
                                                 double eta,
                                                 double response_scale,
                                                 int n_hybrid) {
  gradient_rf::SplitSearchConfig config;
  config.min_leaf = min_leaf;
  config.h_base = h_base;
  config.tol = tol;
  config.max_iter = max_iter;
  config.max_step = (max_step == NA_INTEGER) ? gradient_rf::kNAInteger : max_step;
  config.n_starts = n_starts;
  config.n_hybrid = n_hybrid;
  config.eta = NumericVector::is_na(eta) ? gradient_rf::na_real() : eta;
  config.response_scale = response_scale;
  gradient_rf::check_split_config(config);
  return config;
}

std::uint64_t seed_from_r(int salt = 0) {
  std::uint64_t hi = static_cast<std::uint64_t>(
      std::floor(R::unif_rand() * 4294967296.0));
  std::uint64_t lo = static_cast<std::uint64_t>(
      std::floor(R::unif_rand() * 4294967296.0));
  return (hi << 32) ^ lo ^ static_cast<std::uint64_t>(salt + 1);
}

std::vector<double> numeric_vector_to_std(NumericVector x) {
  std::vector<double> out(static_cast<std::size_t>(x.size()));
  for (R_xlen_t i = 0; i < x.size(); ++i) {
    out[static_cast<std::size_t>(i)] = x[i];
  }
  return out;
}

IntegerVector zero_based_to_integer_vector(const std::vector<int>& idx0) {
  IntegerVector out(static_cast<R_xlen_t>(idx0.size()));
  for (std::size_t i = 0; i < idx0.size(); ++i) {
    out[static_cast<R_xlen_t>(i)] = idx0[i] + 1;
  }
  return out;
}

std::vector<double> matrix_to_row_major(NumericMatrix X) {
  int n = X.nrow();
  int p = X.ncol();
  std::vector<double> out(static_cast<std::size_t>(n) * static_cast<std::size_t>(p));
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < p; ++j) {
      out[static_cast<std::size_t>(i) * static_cast<std::size_t>(p) +
          static_cast<std::size_t>(j)] = X(i, j);
    }
  }
  return out;
}

gradient_rf::ForestData forest_data_from_matrix(NumericMatrix X, NumericVector y) {
  gradient_rf::ForestData data;
  data.n = X.nrow();
  data.p = X.ncol();
  data.x = matrix_to_row_major(X);
  data.y = numeric_vector_to_std(y);
  return data;
}

List packed_tree_to_list(const gradient_rf::PackedTree& tree) {
  LogicalVector leaf(static_cast<R_xlen_t>(tree.is_leaf.size()));
  for (std::size_t i = 0; i < tree.is_leaf.size(); ++i) {
    leaf[static_cast<R_xlen_t>(i)] = tree.is_leaf[i] == 1;
  }
  return List::create(
      _["feature"] = wrap(tree.feature),
      _["threshold"] = wrap(tree.threshold),
      _["left"] = wrap(tree.left),
      _["right"] = wrap(tree.right),
      _["prediction"] = wrap(tree.prediction),
      _["probability"] = wrap(tree.probability),
      _["is_leaf"] = leaf);
}

gradient_rf::PackedTree packed_tree_from_list(List tree) {
  gradient_rf::PackedTree out;
  out.feature = as<std::vector<int> >(tree["feature"]);
  out.threshold = as<std::vector<double> >(tree["threshold"]);
  out.left = as<std::vector<int> >(tree["left"]);
  out.right = as<std::vector<int> >(tree["right"]);
  out.prediction = as<std::vector<double> >(tree["prediction"]);
  out.probability = as<std::vector<double> >(tree["probability"]);

  LogicalVector leaf = tree["is_leaf"];
  out.is_leaf.resize(static_cast<std::size_t>(leaf.size()));
  for (R_xlen_t i = 0; i < leaf.size(); ++i) {
    out.is_leaf[static_cast<std::size_t>(i)] = (leaf[i] == TRUE) ? 1 : 0;
  }

  gradient_rf::validate_tree(out);
  return out;
}

std::vector<gradient_rf::PackedTree> packed_forest_from_list(List trees) {
  std::vector<gradient_rf::PackedTree> out;
  out.reserve(static_cast<std::size_t>(trees.size()));
  for (R_xlen_t b = 0; b < trees.size(); ++b) {
    out.push_back(packed_tree_from_list(as<List>(trees[b])));
  }
  return out;
}

void validate_predict_matrix(NumericMatrix X) {
  for (int j = 0; j < X.ncol(); ++j) {
    for (int i = 0; i < X.nrow(); ++i) {
      double x_val = X(i, j);
      if (!NumericVector::is_na(x_val) && !gradient_rf::finite_number(x_val)) {
        stop("X must contain finite values or NA.");
      }
    }
  }
}

List forest_diagnostics_to_list(const gradient_rf::ForestDiagnostics& diagnostic,
                                bool permutation) {
  NumericVector predictions = wrap(diagnostic.predictions);
  for (R_xlen_t i = 0; i < predictions.size(); ++i) {
    if (diagnostic.counts[static_cast<std::size_t>(i)] == 0) predictions[i] = NA_REAL;
  }
  NumericVector variable_importance = wrap(diagnostic.variable_importance);
  for (R_xlen_t j = 0; j < variable_importance.size(); ++j) {
    if (gradient_rf::missing_number(variable_importance[j])) variable_importance[j] = NA_REAL;
  }
  SEXP importance_out = permutation ? static_cast<SEXP>(variable_importance) : R_NilValue;
  return List::create(
      _["predictions"] = predictions,
      _["counts"] = wrap(diagnostic.counts),
      _["variable_importance"] = importance_out);
}

}  // namespace

// [[Rcpp::export]]
List cpp_fit_gradient_forest_multidim(NumericMatrix X,
                                      NumericVector y,
                                      int n_trees,
                                      int sample_size,
                                      bool replace,
                                      double max_depth,
                                      int min_leaf,
                                      double min_improvement,
                                      int mtry,
                                      bool classification,
                                      int h_base,
                                      double tol,
                                      int max_iter,
                                      int max_step,
                                      int n_starts,
                                      double eta,
                                      int num_threads,
                                      bool store_inbag_indices,
                                      double response_scale = 1.0,
                                      int n_hybrid = 0,
                                      bool presort_features = true,
                                      bool collect_impurity = false,
                                      bool compute_oob = false,
                                      bool permutation_importance = false,
                                      int diagnostic_seed = 1) {
  Rcpp::RNGScope scope;
  if (diagnostic_seed == NA_INTEGER) stop("diagnostic_seed must be a non-missing integer.");

  gradient_rf::ForestData data = forest_data_from_matrix(X, y);

  gradient_rf::ForestFitOptions options;
  options.n_trees = n_trees;
  options.sample_size = sample_size;
  options.replace = replace;
  options.max_depth = NumericVector::is_na(max_depth) ? std::numeric_limits<double>::infinity() : max_depth;
  options.min_leaf = min_leaf;
  options.min_improvement = min_improvement;
  options.mtry = mtry;
  options.classification = classification;
  options.num_threads = num_threads;
  options.keep_inbag_samples = store_inbag_indices || compute_oob || permutation_importance;
  options.collect_impurity = collect_impurity;
  options.presort_features = presort_features;
  options.split = make_split_config(
      min_leaf, h_base, tol, max_iter, max_step, n_starts, eta,
      response_scale, n_hybrid);
  options.tree_seeds.resize(static_cast<std::size_t>(std::max(0, n_trees)));
  for (int b = 0; b < n_trees; ++b) {
    options.tree_seeds[static_cast<std::size_t>(b)] = seed_from_r(b);
  }

  gradient_rf::ForestFit fit = gradient_rf::fit_gradient_forest(data, options);

  List diagnostics;
  if (compute_oob || permutation_importance) {
    diagnostics = forest_diagnostics_to_list(gradient_rf::forest_diagnostics(
        data, fit.packed_trees, fit.inbag_samples, classification, compute_oob,
        permutation_importance,
        static_cast<std::uint64_t>(static_cast<std::int64_t>(diagnostic_seed)),
        num_threads), permutation_importance);
  }

  List packed_trees(n_trees);
  List inbag = store_inbag_indices ? List(n_trees) : List::create();
  IntegerVector tree_depths(n_trees);
  IntegerVector tree_node_counts(n_trees);
  IntegerVector tree_leaf_counts(n_trees);
  NumericVector tree_leaf_depth_sums(n_trees);

  for (int b = 0; b < n_trees; ++b) {
    if (store_inbag_indices) {
      inbag[b] = zero_based_to_integer_vector(
          fit.inbag_samples[static_cast<std::size_t>(b)]);
    }

    const gradient_rf::PackedTree& tree = fit.packed_trees[static_cast<std::size_t>(b)];
    packed_trees[b] = packed_tree_to_list(tree);
    tree_depths[b] = tree.max_depth;
    tree_node_counts[b] = tree.size();
    tree_leaf_counts[b] = tree.leaf_count;
    tree_leaf_depth_sums[b] = static_cast<double>(tree.leaf_depth_sum);
  }

  SEXP inbag_out = store_inbag_indices ? static_cast<SEXP>(inbag) : R_NilValue;
  NumericVector variable_importance = wrap(fit.variable_importance);
  SEXP importance_out = collect_impurity ? static_cast<SEXP>(variable_importance) : R_NilValue;
  SEXP diagnostics_out = (compute_oob || permutation_importance) ?
    static_cast<SEXP>(diagnostics) : R_NilValue;

  return List::create(
      _["packed_trees"] = packed_trees,
      _["inbag"] = inbag_out,
      _["tree_depths"] = tree_depths,
      _["tree_node_counts"] = tree_node_counts,
      _["tree_leaf_counts"] = tree_leaf_counts,
      _["tree_leaf_depth_sums"] = tree_leaf_depth_sums,
      _["variable_importance"] = importance_out,
      _["diagnostics"] = diagnostics_out);
}

// [[Rcpp::export]]
List cpp_gradient_forest_diagnostics(NumericMatrix X,
                                    NumericVector y,
                                    List trees,
                                    List inbag,
                                    bool classification = false,
                                    bool oob = true,
                                    bool permutation = false,
                                    int seed = 1,
                                    int num_threads = 1) {
  if (seed == NA_INTEGER) stop("seed must be a non-missing integer.");
  if (inbag.size() != trees.size()) {
    stop("inbag must contain one sample-index vector per tree.");
  }
  gradient_rf::ForestData data = forest_data_from_matrix(X, y);
  std::vector<gradient_rf::PackedTree> packed_trees = packed_forest_from_list(trees);
  std::vector<std::vector<int> > samples;
  samples.reserve(static_cast<std::size_t>(inbag.size()));
  for (R_xlen_t b = 0; b < inbag.size(); ++b) {
    NumericVector sample = as<NumericVector>(inbag[b]);
    std::vector<int> sample0;
    sample0.reserve(static_cast<std::size_t>(sample.size()));
    for (double row : sample) {
      if (!gradient_rf::finite_number(row) || row != std::floor(row) ||
          row < 1 || row > data.n) {
        stop("inbag contains invalid 1-based row indices outside X/y.");
      }
      sample0.push_back(static_cast<int>(row) - 1);
    }
    samples.push_back(std::move(sample0));
  }
  gradient_rf::ForestDiagnostics diagnostic = gradient_rf::forest_diagnostics(
      data, packed_trees, samples, classification, oob, permutation,
      static_cast<std::uint64_t>(static_cast<std::int64_t>(seed)), num_threads);
  return forest_diagnostics_to_list(diagnostic, permutation);
}

// [[Rcpp::export]]
NumericVector cpp_predict_packed_forest_mean(NumericMatrix X,
                                             List trees,
                                             int num_threads = 1) {
  validate_predict_matrix(X);
  std::vector<double> x = matrix_to_row_major(X);
  std::vector<gradient_rf::PackedTree> packed_trees = packed_forest_from_list(trees);
  std::vector<double> pred = gradient_rf::predict_packed_forest_mean(
      x.data(), X.nrow(), X.ncol(), packed_trees, num_threads);
  return wrap(pred);
}

// [[Rcpp::export]]
NumericMatrix cpp_predict_packed_forest_all(NumericMatrix X,
                                            List trees,
                                            int num_threads = 1) {
  validate_predict_matrix(X);
  int n = X.nrow();
  int n_trees = trees.size();
  std::vector<double> x = matrix_to_row_major(X);
  std::vector<gradient_rf::PackedTree> packed_trees = packed_forest_from_list(trees);
  std::vector<double> pred = gradient_rf::predict_packed_forest_all(
      x.data(), n, X.ncol(), packed_trees, num_threads);

  NumericMatrix out(n, n_trees);
  for (int i = 0; i < n; ++i) {
    for (int b = 0; b < n_trees; ++b) {
      out(i, b) = pred[static_cast<std::size_t>(i) * static_cast<std::size_t>(n_trees) +
                       static_cast<std::size_t>(b)];
    }
  }
  return out;
}
