/*-------------------------------------------------------------------------------
 This file is part of lightRF.
 Copyright (C) 2026 Shreyas Swaminathan
 SPDX-License-Identifier: GPL-3.0-only
 Licensed under GNU GPL version 3. See LICENSE.md for the full license.
-------------------------------------------------------------------------------*/

#pragma once

#include "node_routing.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace gradient_rf {

inline constexpr int kNAInteger = std::numeric_limits<int>::min();

inline double na_real() {
  return std::numeric_limits<double>::quiet_NaN();
}

inline bool finite_number(double x) {
  return std::isfinite(x);
}

inline bool missing_number(double x) {
  return std::isnan(x);
}

inline double split_midpoint(double left, double right) {
  // Scaling before addition avoids overflow when both finite endpoints are
  // close to the largest representable double.  If rounding lands on the
  // right endpoint, use the left endpoint so x <= threshold reproduces the
  // sorted partition even for adjacent floating-point values.
  double midpoint = 0.5 * left + 0.5 * right;
  if (midpoint < left || !(midpoint < right)) return left;
  return midpoint;
}

struct SplitSearchConfig {
  int min_leaf = 5;
  // Base half-window. The effective value grows as floor(sqrt(n_node) / 2)
  // and is capped at floor((n_node - 1) / 4).
  int h_base = 25;
  double tol = 1e-8;
  int max_iter = 40;
  // Optional cap on the absolute continuous-rank step per iteration.
  int max_step = kNAInteger;
  // Fixed number of stratified starts at every gradient-searched node.
  int n_starts = 1;
  // Zero keeps pure gradient search. A positive value uses exhaustive CART
  // whenever n_node is at most this threshold.
  int n_hybrid = 0;
  // Initial learning rate for eta_t = eta / (sqrt(t) * 2^r), where t counts
  // accepted split-index changes and r counts gradient-sign reversals.
  double eta = na_real();
  // Global training-response SD. Regression gradients are divided by its square.
  double response_scale = 1.0;
};

struct SplitResult {
  bool found = false;
  int split_index = kNAInteger;
  double threshold = na_real();
  double split_sse = std::numeric_limits<double>::infinity();
};

struct BestSplitResult {
  bool found = false;
  int feature = kNAInteger;  // 1-based R indices.
  double threshold = na_real();
  int split_index = kNAInteger;
  double split_sse = std::numeric_limits<double>::infinity();
  double improvement = -std::numeric_limits<double>::infinity();
  std::vector<int> left;   // 0-based row indices.
  std::vector<int> right;  // 0-based row indices.
};

struct PackedTree {
  std::vector<int> feature;       // 1-based, 0 for leaves.
  std::vector<double> threshold;
  std::vector<int> left;          // 1-based node ids, 0 for leaves.
  std::vector<int> right;         // 1-based node ids, 0 for leaves.
  std::vector<double> prediction;
  std::vector<double> probability;
  std::vector<int> is_leaf;       // 1 for leaf, 0 otherwise.
  // Allocated only when impurity importance was requested while fitting.
  std::vector<double> impurity_importance;
  int max_depth = 0;
  int leaf_count = 0;
  std::int64_t leaf_depth_sum = 0;

  int size() const {
    return static_cast<int>(is_leaf.size());
  }
};

struct ForestData {
  int n = 0;
  int p = 0;
  std::vector<double> x;  // row-major, length n * p.
  std::vector<double> y;

  double x_value(int row0, int col0) const {
    return x[static_cast<std::size_t>(row0) * static_cast<std::size_t>(p) +
             static_cast<std::size_t>(col0)];
  }

  double y_value(int row0) const {
    return y[static_cast<std::size_t>(row0)];
  }
};

struct ForestFitOptions {
  int n_trees = 100;
  int sample_size = 0;
  bool replace = true;
  double max_depth = std::numeric_limits<double>::infinity();
  int min_leaf = 5;
  double min_improvement = 1e-6;
  int mtry = 1;
  bool classification = false;
  int num_threads = 1;
  // Retain per-tree bootstrap/subsample indices only when the caller needs
  // in-bag or OOB diagnostics after fitting.
  bool keep_inbag_samples = true;
  bool collect_impurity = false;
  // Reuse feature orderings by default. Node-local sorting remains available
  // for callers that need to avoid the additional presorting workspace.
  bool presort_features = true;
  SplitSearchConfig split;
  std::vector<std::uint64_t> tree_seeds;
};

struct ForestFit {
  std::vector<PackedTree> packed_trees;
  std::vector<std::vector<int> > inbag_samples;  // 0-based.
  std::vector<double> variable_importance;
};

struct TreeFitResult {
  PackedTree tree;
  std::vector<int> sample;
  std::string error;
  bool success = false;
};

using GlobalFeatureOrder = lightrf_routing::FeatureOrder;
using PresortedTreeWorkspace = lightrf_routing::Workspace;
using NodeRows = lightrf_routing::NodeRows;

inline void check_split_config(const SplitSearchConfig& config) {
  if (config.min_leaf < 1) {
    throw std::invalid_argument("min_leaf must be at least 1.");
  }
  if (config.h_base < 1) {
    throw std::invalid_argument("h_base must be at least 1.");
  }
  if (config.tol < 0.0 || !finite_number(config.tol)) {
    throw std::invalid_argument("tol must be a finite non-negative value.");
  }
  if (config.max_iter < 1) {
    throw std::invalid_argument("max_iter must be at least 1.");
  }
  if (config.n_starts < 1) {
    throw std::invalid_argument("n_starts must be at least 1.");
  }
  if (config.n_hybrid < 0) {
    throw std::invalid_argument("n_hybrid must be non-negative.");
  }
  if (config.max_step != kNAInteger && config.max_step < 1) {
    throw std::invalid_argument("max_step must be positive when supplied.");
  }
  if (!missing_number(config.eta) &&
      (!finite_number(config.eta) || config.eta <= 0.0)) {
    throw std::invalid_argument("eta must be a positive finite value when supplied.");
  }
  if (!finite_number(config.response_scale) || config.response_scale <= 0.0) {
    throw std::invalid_argument("response_scale must be a positive finite value.");
  }
}

inline double gradient_initial_eta(int n_node, const SplitSearchConfig& config) {
  if (!missing_number(config.eta)) return config.eta;
  double n = static_cast<double>(n_node);
  return std::max(1.0, std::max(std::sqrt(n), n / 100.0));
}

inline double calibrate_regression_gradient(double gradient,
                                            const SplitSearchConfig& config) {
  return gradient / (config.response_scale * config.response_scale);
}

template <typename Vec>
inline double range_sum(const Vec& prefix, int l, int r) {
  if (l > r) return 0.0;
  double out = prefix[static_cast<std::size_t>(r - 1)];
  if (l > 1) out -= prefix[static_cast<std::size_t>(l - 2)];
  return out;
}

template <typename Vec>
inline double node_split_sse_from_total(
    const Vec& prefix,
    double node_sum_squares,
    int l,
    int k,
    int r) {
  if (k < l || k >= r) return std::numeric_limits<double>::infinity();

  int n_left = k - l + 1;
  int n_right = r - k;
  double sum_left = range_sum(prefix, l, k);
  double sum_right = range_sum(prefix, k + 1, r);
  double loss = node_sum_squares -
    (sum_left * sum_left) / static_cast<double>(n_left) -
    (sum_right * sum_right) / static_cast<double>(n_right);
  if (loss < 0.0 && std::abs(loss) < 1e-10) return 0.0;
  return loss;
}

inline double binary_count_loss(double positive_count, int n) {
  if (n <= 0) return 0.0;
  double loss = positive_count - (positive_count * positive_count) / static_cast<double>(n);
  if (loss < 0.0 && std::abs(loss) < 1e-10) return 0.0;
  return loss;
}

template <typename Vec>
inline double range_binary_count_loss(const Vec& prefix, int l, int r) {
  int n = r - l + 1;
  if (n <= 0) return 0.0;
  return binary_count_loss(range_sum(prefix, l, r), n);
}

template <typename Vec>
inline double node_split_binary_count_loss(const Vec& prefix, int l, int k, int r) {
  if (k < l || k >= r) return std::numeric_limits<double>::infinity();
  return range_binary_count_loss(prefix, l, k) +
         range_binary_count_loss(prefix, k + 1, r);
}

template <typename Vec>
inline double node_mean(const Vec& prefix, int l, int r) {
  return range_sum(prefix, l, r) / static_cast<double>(r - l + 1);
}

template <typename Vec>
inline double local_mean_by_index(const Vec& prefix, int l, int r, int k, int h_n) {
  int a = std::max(l, k - h_n);
  int b = std::min(r, k + h_n);
  return range_sum(prefix, a, b) / static_cast<double>(b - a + 1);
}

inline int node_half_width(int h_base, int n_node) {
  if (n_node <= 0) return 0;
  int growing_window = static_cast<int>(
      std::floor(std::sqrt(static_cast<double>(n_node)) / 2.0));
  int locality_cap = (n_node - 1) / 4;
  return std::max(
      1,
      std::min(locality_cap, std::max(h_base, growing_window)));
}

// Inputs are finite feature values sorted in nondecreasing order. Gradient
// search needs neighboring cuts, not a materialized list of all cuts.
// Observation-rank strata and right-snapping choose starts without counting
// admissible boundaries. Repeated snapped starts are skipped without redraws.
template <typename Vec>
class SortedSplitBoundaries {
 public:
  SortedSplitBoundaries(const Vec& x, int l, int r, int min_leaf,
                        int supplied_count = -1)
      : x_(x), l_(l), r_(r), lower_(l + min_leaf - 1),
        upper_(r - min_leaf) {
    // Experimental count-free policy. No traversal/count of all boundaries.
    (void)supplied_count;
    if (lower_ > upper_ ||
        !(x_[static_cast<std::size_t>(lower_ - 1)] <
          x_[static_cast<std::size_t>(upper_)])) return;
    nonempty_ = true;
    first_ = is_valid(lower_) ? lower_ :
      upper_bound_index(x_[static_cast<std::size_t>(lower_ - 1)], lower_ - 1, r_);
    last_ = is_valid(upper_) ? upper_ :
      lower_bound_index(x_[static_cast<std::size_t>(upper_)], l_ - 1, upper_ + 1);
  }

  bool empty() const { return !nonempty_; }
  int rank_span() const { return nonempty_ ? last_ - lower_ + 1 : 0; }
  int start_lower() const { return lower_; }
  int front() const { return first_; }
  int back() const { return last_; }
  bool is_valid(int k) const {
    return k >= lower_ && k <= upper_ &&
      x_[static_cast<std::size_t>(k - 1)] < x_[static_cast<std::size_t>(k)];
  }
  int right_snap(int k) const {
    if (empty() || k < lower_ || k > last_) return kNAInteger;
    if (is_valid(k)) return k;
    // last_ is itself admissible; its following observation terminates any tie.
    return upper_bound_index(x_[static_cast<std::size_t>(k - 1)], k, last_ + 1);
  }

  int nearest(double position) const {
    if (empty() || !finite_number(position)) return kNAInteger;
    if (position <= static_cast<double>(first_)) return first_;
    if (position >= static_cast<double>(last_)) return last_;
    int lo = static_cast<int>(std::floor(position));
    int hi = static_cast<int>(std::ceil(position));
    if (!is_valid(lo)) {
      lo = is_valid(lo - 1) ? lo - 1 :
        lower_bound_index(x_[static_cast<std::size_t>(lo)], l_ - 1, lo + 1);
    }
    if (!is_valid(hi)) {
      hi = is_valid(hi + 1) ? hi + 1 :
        upper_bound_index(x_[static_cast<std::size_t>(hi - 1)], hi - 1, r_);
    }
    return (std::abs(position - static_cast<double>(lo)) <=
            std::abs(static_cast<double>(hi) - position)) ? lo : hi;
  }

  int adjacent(int k, bool right) const {
    if (!is_valid(k)) return kNAInteger;
    if (right) {
      if (k == last_) return kNAInteger;
      if (is_valid(k + 1)) return k + 1;
      if (is_valid(k + 2)) return k + 2;
      return upper_bound_index(x_[static_cast<std::size_t>(k)], k, r_);
    }
    if (k == first_) return kNAInteger;
    if (is_valid(k - 1)) return k - 1;
    if (is_valid(k - 2)) return k - 2;
    return lower_bound_index(x_[static_cast<std::size_t>(k - 1)], l_ - 1, k);
  }

 private:
  int lower_bound_index(double value, int begin, int end) const {
    while (begin < end) {
      int mid = begin + (end - begin) / 2;
      if (x_[static_cast<std::size_t>(mid)] < value) begin = mid + 1;
      else end = mid;
    }
    return begin;
  }

  int upper_bound_index(double value, int begin, int end) const {
    while (begin < end) {
      int mid = begin + (end - begin) / 2;
      if (value < x_[static_cast<std::size_t>(mid)]) end = mid;
      else begin = mid + 1;
    }
    return begin;
  }

  const Vec& x_;
  int l_, r_, lower_, upper_;
  bool nonempty_ = false;
  int first_ = kNAInteger;
  int last_ = kNAInteger;
};

template <typename Boundaries>
inline bool advance_continuous_rank(
    double& rank_position,
    double step,
    int k_curr,
    const Boundaries& valid_k,
    int& k_prop,
    bool accumulate_subrank_updates = true) {
  k_prop = k_curr;
  if (valid_k.empty() || !finite_number(rank_position) || step == 0.0 ||
      std::isnan(step)) {
    return false;
  }

  const double lower_bound = static_cast<double>(valid_k.front());
  const double upper_bound = static_cast<double>(valid_k.back());
  auto clamp_rank = [lower_bound, upper_bound](double value) {
    return std::max(lower_bound, std::min(upper_bound, value));
  };

  if (!finite_number(step)) {
    rank_position = step > 0.0 ? upper_bound : lower_bound;
    k_prop = valid_k.nearest(rank_position);
    return k_prop != kNAInteger && k_prop != k_curr;
  }

  double proposed_position = clamp_rank(rank_position + step);
  k_prop = valid_k.nearest(proposed_position);
  if (k_prop != kNAInteger && k_prop != k_curr) {
    rank_position = proposed_position;
    return true;
  }

  if (!accumulate_subrank_updates) {
    rank_position = proposed_position;
    return false;
  }

  // While the projection remains at k_curr, both the gradient and eta_t are
  // unchanged. Accumulate those identical sub-rank updates in closed form so
  // no gradient is recomputed and T_max counts only actual split-index moves.
  if (!valid_k.is_valid(k_curr)) return false;

  double updates = 0.0;
  double boundary = rank_position;
  if (step > 0.0) {
    int next = valid_k.adjacent(k_curr, true);
    if (next == kNAInteger) {
      rank_position = upper_bound;
      return false;
    }
    boundary = 0.5 * static_cast<double>(k_curr) +
               0.5 * static_cast<double>(next);
    updates = std::floor((boundary - rank_position) / step) + 1.0;
  } else {
    int previous = valid_k.adjacent(k_curr, false);
    if (previous == kNAInteger) {
      rank_position = lower_bound;
      return false;
    }
    boundary = 0.5 * static_cast<double>(previous) +
               0.5 * static_cast<double>(k_curr);
    updates = std::ceil((rank_position - boundary) / (-step));
    updates = std::max(1.0, updates);
  }

  if (!finite_number(updates) || updates < 1.0) return false;
  proposed_position = clamp_rank(rank_position + updates * step);
  k_prop = valid_k.nearest(proposed_position);

  // Guard against a floating-point product landing back inside k_curr's
  // projection cell. The lower rank wins exact ties, hence only rightward
  // movement needs nextafter to cross the midpoint strictly.
  if (k_prop == k_curr) {
    proposed_position = step > 0.0
      ? std::nextafter(boundary, std::numeric_limits<double>::infinity())
      : boundary;
    proposed_position = clamp_rank(proposed_position);
    k_prop = valid_k.nearest(proposed_position);
  }

  if (k_prop == kNAInteger || k_prop == k_curr) return false;
  rank_position = proposed_position;
  return true;
}

template <typename XVec, typename PrefixVec>
inline SplitResult exact_cart_split_sorted_regression(
    const XVec& x_sorted,
    const PrefixVec& prefix,
    double node_sum_squares,
    int l,
    int r,
    int min_leaf) {
  SplitResult result;
  int k_lo = l + min_leaf - 1;
  int k_hi = r - min_leaf;

  // Scan legal cuts in ascending order; strict loss comparison keeps the
  // first cut when costs tie.
  for (int k = k_lo; k <= k_hi; ++k) {
    if (!(x_sorted[static_cast<std::size_t>(k - 1)] <
          x_sorted[static_cast<std::size_t>(k)])) {
      continue;
    }

    double cost = node_split_sse_from_total(prefix, node_sum_squares, l, k, r);
    if (finite_number(cost) && (!result.found || cost < result.split_sse)) {
      result.found = true;
      result.split_index = k;
      result.threshold = split_midpoint(
          x_sorted[static_cast<std::size_t>(k - 1)],
          x_sorted[static_cast<std::size_t>(k)]);
      result.split_sse = cost;
    }
  }

  return result;
}

template <typename XVec, typename PrefixVec>
inline SplitResult exact_cart_split_sorted_binary_counts(
    const XVec& x_sorted,
    const PrefixVec& prefix_pos,
    int l,
    int r,
    int min_leaf) {
  SplitResult result;
  int k_lo = l + min_leaf - 1;
  int k_hi = r - min_leaf;

  if (k_lo > k_hi) return result;

  // Scan legal cuts in ascending order; strict loss comparison keeps the
  // first cut when costs tie.
  for (int k = k_lo; k <= k_hi; ++k) {
    if (!(x_sorted[static_cast<std::size_t>(k - 1)] <
          x_sorted[static_cast<std::size_t>(k)])) {
      continue;
    }

    double cost = node_split_binary_count_loss(prefix_pos, l, k, r);
    if (finite_number(cost) && (!result.found || cost < result.split_sse)) {
      result.found = true;
      result.split_index = k;
      result.threshold = split_midpoint(
          x_sorted[static_cast<std::size_t>(k - 1)],
          x_sorted[static_cast<std::size_t>(k)]);
      result.split_sse = cost;
    }
  }

  return result;
}

template <typename Rng>
inline int sample_index_rng(int n, Rng& rng) {
  if (n <= 1) return 0;
  std::uniform_int_distribution<int> dist(0, n - 1);
  return dist(rng);
}

template <typename Sampler>
inline int stratified_sample_index(
    int n,
    int n_strata,
    int stratum,
    Sampler sample_index_fn) {
  if (n <= 0 || n_strata <= 0 || stratum < 0 || stratum >= n_strata) {
    return kNAInteger;
  }

  std::int64_t lo_numer = static_cast<std::int64_t>(stratum) * n;
  std::int64_t hi_numer = static_cast<std::int64_t>(stratum + 1) * n;
  int lo = static_cast<int>(lo_numer / n_strata);
  int hi_exclusive = static_cast<int>(hi_numer / n_strata);
  int width = hi_exclusive - lo;
  if (width <= 0) return kNAInteger;
  return lo + sample_index_fn(width);
}

inline std::vector<int> sample_features_rng(int p, int mtry, std::mt19937_64& rng) {
  std::vector<int> features(static_cast<std::size_t>(p));
  std::iota(features.begin(), features.end(), 0);

  mtry = std::max(1, std::min(mtry, p));
  for (int i = 0; i < mtry; ++i) {
    int j = i + sample_index_rng(p - i, rng);
    std::swap(features[static_cast<std::size_t>(i)], features[static_cast<std::size_t>(j)]);
  }

  features.resize(static_cast<std::size_t>(mtry));
  return features;
}

// A small open-addressed hashmap from split rank to its insertion-order cache
// index. The ordered vectors remain authoritative for gradients and final RSS
// scoring; bucket order must never affect the search trajectory or tie rules.
class GradientCacheIndex {
 public:
  struct Lookup {
    std::size_t bucket;
    int index;
  };

  GradientCacheIndex(const std::vector<int>& ranks, std::size_t max_entries)
      : ranks_(ranks) {
    if (max_entries > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      throw std::length_error("Gradient cache index is too large.");
    }
    std::size_t buckets = 8;
    shift_ = 61;
    while (buckets / 2 < max_entries) {
      if (buckets > slots_.max_size() / 2) {
        throw std::length_error("Gradient cache capacity overflow.");
      }
      buckets *= 2;
      --shift_;
    }
    slots_.assign(buckets, kNAInteger);
    mask_ = buckets - 1;
  }

  Lookup find(int rank) const {
    // Use the high multiplication bits so nearby/regularly spaced ranks do
    // not all collide through the low bits of a power-of-two bucket mask.
    std::uint64_t mixed = static_cast<std::uint64_t>(static_cast<std::uint32_t>(rank)) *
      UINT64_C(11400714819323198485);
    std::size_t bucket = static_cast<std::size_t>(mixed >> shift_);
    for (;;) {
      int index = slots_[bucket];
      if (index == kNAInteger || ranks_[static_cast<std::size_t>(index)] == rank) {
        return Lookup{bucket, index};
      }
      bucket = (bucket + 1) & mask_;
    }
  }

  // Insert only a missing lookup, after appending its rank to ranks_. The
  // caller's max_entries bound keeps the table at most half full, so every
  // probe terminates. No other insertion may occur between find and insert.
  void insert(const Lookup& missing, int index) {
    slots_[missing.bucket] = index;
  }

 private:
  const std::vector<int>& ranks_;
  std::vector<int> slots_;
  std::size_t mask_ = 0;
  unsigned int shift_ = 0;
};

// Membership only for positive, 1-based split ranks. Keep any iteration order
// in the caller's vectors; kNAInteger is reserved for empty buckets.
class VisitedCutSet {
 public:
  explicit VisitedCutSet(std::size_t max_entries) {
    if (max_entries > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      throw std::length_error("Visited cut set is too large.");
    }
    std::size_t buckets = 8;
    shift_ = 61;
    while (buckets / 2 < max_entries) {
      if (buckets > slots_.max_size() / 2) {
        throw std::length_error("Visited cut capacity overflow.");
      }
      buckets *= 2;
      --shift_;
    }
    slots_.assign(buckets, kNAInteger);
    mask_ = buckets - 1;
  }

  // Returns true only for a newly inserted rank. The caller's max_entries
  // bound keeps the table at most half full, so every probe terminates.
  bool insert(int rank) {
    std::size_t bucket = find_bucket(rank);
    if (slots_[bucket] != kNAInteger) return false;
    slots_[bucket] = rank;
    return true;
  }

 private:
  std::size_t find_bucket(int rank) const {
    std::uint64_t mixed = static_cast<std::uint64_t>(static_cast<std::uint32_t>(rank)) *
      UINT64_C(11400714819323198485);
    std::size_t bucket = static_cast<std::size_t>(mixed >> shift_);
    while (slots_[bucket] != kNAInteger && slots_[bucket] != rank) {
      bucket = (bucket + 1) & mask_;
    }
    return bucket;
  }

  std::vector<int> slots_;
  std::size_t mask_ = 0;
  unsigned int shift_ = 0;
};

template <typename XVec, typename Sampler, typename PrefixVec>
inline SplitResult gd_split_sorted_decay_with_sampler(
    const XVec& x_sorted,
    const PrefixVec& prefix,
    double node_sum_squares,
    int l,
    int r,
    const SplitSearchConfig& config,
    Sampler sample_index_fn,
    int supplied_valid_count = -1) {
  SplitResult result;

  int n_node = r - l + 1;
  if (config.min_leaf > n_node / 2) return result;

  if (config.n_hybrid > 0 && n_node <= config.n_hybrid) {
    return exact_cart_split_sorted_regression(
        x_sorted, prefix, node_sum_squares, l, r, config.min_leaf);
  }

  SortedSplitBoundaries<XVec> valid_k(x_sorted, l, r, config.min_leaf, supplied_valid_count);
  if (valid_k.empty()) return result;

  double eta_node = gradient_initial_eta(n_node, config);
  double mu_node = node_mean(prefix, l, r);
  int n_starts = std::min(config.n_starts, valid_k.rank_span());
  const int h_n = node_half_width(config.h_base, n_node);
  std::vector<int> cached_k;
  std::vector<double> cached_gradient;
  std::size_t cache_capacity =
      static_cast<std::size_t>(n_starts) * static_cast<std::size_t>(config.max_iter);
  cached_k.reserve(cache_capacity);
  cached_gradient.reserve(cache_capacity);
  GradientCacheIndex gradient_index(cached_k, cache_capacity);
  std::vector<int> endpoint_k;
  endpoint_k.reserve(static_cast<std::size_t>(n_starts));

  int previous_start = kNAInteger;
  for (int start = 0; start < n_starts; ++start) {
    int start_offset = stratified_sample_index(
        valid_k.rank_span(), n_starts, start, sample_index_fn);
    int k_curr = valid_k.right_snap(valid_k.start_lower() + start_offset);
    // Snapped starts are nondecreasing, so adjacent equality finds every duplicate.
    if (k_curr == previous_start) continue;
    previous_start = k_curr;
    double rank_position = static_cast<double>(k_curr);
    double previous_grad = na_real();
    int sign_reversals = 0;

    for (int move = 0; move < config.max_iter; ++move) {
      auto cached = gradient_index.find(k_curr);
      double grad = na_real();
      if (cached.index != kNAInteger) {
        grad = cached_gradient[static_cast<std::size_t>(cached.index)];
      } else {
        int n_left = k_curr - l + 1;
        double mu_left = node_mean(prefix, l, k_curr);
        double mu_right = node_mean(prefix, k_curr + 1, r);
        double p_left = static_cast<double>(n_left) / static_cast<double>(n_node);
        double mu_c_hat = local_mean_by_index(prefix, l, r, k_curr, h_n);
        if (!finite_number(mu_c_hat) || (1.0 - p_left) <= 1e-12) {
          break;
        }

        double raw_grad = -(mu_left - mu_node) *
          (2.0 * mu_c_hat - mu_left - mu_right) / (1.0 - p_left);
        grad = calibrate_regression_gradient(raw_grad, config);
        cached_k.push_back(k_curr);
        cached_gradient.push_back(grad);
        gradient_index.insert(cached, static_cast<int>(cached_k.size() - 1));
      }
      if (!finite_number(grad) || std::abs(grad) <= config.tol) {
        break;
      }

      bool sign_reversal = finite_number(previous_grad) &&
        ((grad > 0.0 && previous_grad < 0.0) ||
         (grad < 0.0 && previous_grad > 0.0));
      if (sign_reversal) ++sign_reversals;

      double reversal_scale = std::ldexp(1.0, -sign_reversals);
      double effective_eta = eta_node * reversal_scale /
        std::sqrt(static_cast<double>(move + 1));
      double step_cont = -effective_eta * grad;
      if (config.max_step != kNAInteger && config.max_step > 0) {
        step_cont = std::max(-static_cast<double>(config.max_step),
                             std::min(static_cast<double>(config.max_step), step_cont));
      }

      int k_prop = k_curr;
      if (!advance_continuous_rank(
              rank_position, step_cont, k_curr, valid_k, k_prop,
              sign_reversals == 0)) {
        break;
      }

      previous_grad = grad;
      k_curr = k_prop;
    }

    endpoint_k.push_back(k_curr);
  }

  // Search is entirely gradient-directed. Only after every trajectory ends do
  // we score the unique integer ranks it visited and return the empirical CART
  // incumbent. A final T_max proposal is included even though its gradient has
  // not yet been evaluated, and duplicate ranks shared by starts are scored once.
  std::vector<int> visited_k = cached_k;
  visited_k.reserve(cached_k.size() + endpoint_k.size());
  // Cached ranks already have hash membership. Only uncached endpoints need
  // another set; append them in their original first-occurrence order.
  VisitedCutSet uncached_endpoints(endpoint_k.size());
  for (int k : endpoint_k) {
    if (gradient_index.find(k).index == kNAInteger && uncached_endpoints.insert(k)) {
      visited_k.push_back(k);
    }
  }
  for (int k : visited_k) {
    double candidate_cost = node_split_sse_from_total(
        prefix, node_sum_squares, l, k, r);
    if (finite_number(candidate_cost) &&
        (!result.found || candidate_cost < result.split_sse - config.tol)) {
      result.found = true;
      result.split_index = k;
      result.threshold = split_midpoint(
          x_sorted[static_cast<std::size_t>(k - 1)],
          x_sorted[static_cast<std::size_t>(k)]);
      result.split_sse = candidate_cost;
    }
  }

  return result;
}

template <typename XVec, typename Sampler, typename PrefixVec>
inline SplitResult gd_split_sorted_binary_counts_decay_with_sampler(
    const XVec& x_sorted,
    const PrefixVec& prefix_pos,
    int l,
    int r,
    const SplitSearchConfig& config,
    Sampler sample_index_fn,
    int supplied_valid_count = -1) {
  SplitResult result;

  int n_node = r - l + 1;
  if (config.min_leaf > n_node / 2) return result;

  if (config.n_hybrid > 0 && n_node <= config.n_hybrid) {
    return exact_cart_split_sorted_binary_counts(
        x_sorted, prefix_pos, l, r, config.min_leaf);
  }

  SortedSplitBoundaries<XVec> valid_k(x_sorted, l, r, config.min_leaf, supplied_valid_count);
  if (valid_k.empty()) return result;

  double eta_node = gradient_initial_eta(n_node, config);
  double mu_node = node_mean(prefix_pos, l, r);
  int n_starts = std::min(config.n_starts, valid_k.rank_span());
  const int h_n = node_half_width(config.h_base, n_node);
  std::vector<int> cached_k;
  std::vector<double> cached_gradient;
  std::size_t cache_capacity =
      static_cast<std::size_t>(n_starts) * static_cast<std::size_t>(config.max_iter);
  cached_k.reserve(cache_capacity);
  cached_gradient.reserve(cache_capacity);
  GradientCacheIndex gradient_index(cached_k, cache_capacity);
  std::vector<int> endpoint_k;
  endpoint_k.reserve(static_cast<std::size_t>(n_starts));

  int previous_start = kNAInteger;
  for (int start = 0; start < n_starts; ++start) {
    int start_offset = stratified_sample_index(
        valid_k.rank_span(), n_starts, start, sample_index_fn);
    int k_curr = valid_k.right_snap(valid_k.start_lower() + start_offset);
    // Snapped starts are nondecreasing, so adjacent equality finds every duplicate.
    if (k_curr == previous_start) continue;
    previous_start = k_curr;
    double rank_position = static_cast<double>(k_curr);
    double previous_grad = na_real();
    int sign_reversals = 0;

    for (int move = 0; move < config.max_iter; ++move) {
      auto cached = gradient_index.find(k_curr);
      double grad = na_real();
      if (cached.index != kNAInteger) {
        grad = cached_gradient[static_cast<std::size_t>(cached.index)];
      } else {
        int n_left = k_curr - l + 1;
        double mu_left = node_mean(prefix_pos, l, k_curr);
        double mu_right = node_mean(prefix_pos, k_curr + 1, r);
        double p_left = static_cast<double>(n_left) / static_cast<double>(n_node);
        double mu_c_hat = local_mean_by_index(prefix_pos, l, r, k_curr, h_n);
        if (!finite_number(mu_c_hat) || (1.0 - p_left) <= 1e-12) {
          break;
        }

        grad = -(mu_left - mu_node) *
          (2.0 * mu_c_hat - mu_left - mu_right) / (1.0 - p_left);
        cached_k.push_back(k_curr);
        cached_gradient.push_back(grad);
        gradient_index.insert(cached, static_cast<int>(cached_k.size() - 1));
      }
      if (!finite_number(grad) || std::abs(grad) <= config.tol) {
        break;
      }

      bool sign_reversal = finite_number(previous_grad) &&
        ((grad > 0.0 && previous_grad < 0.0) ||
         (grad < 0.0 && previous_grad > 0.0));
      if (sign_reversal) ++sign_reversals;

      double reversal_scale = std::ldexp(1.0, -sign_reversals);
      double effective_eta = eta_node * reversal_scale /
        std::sqrt(static_cast<double>(move + 1));
      double step_cont = -effective_eta * grad;
      if (config.max_step != kNAInteger && config.max_step > 0) {
        step_cont = std::max(-static_cast<double>(config.max_step),
                             std::min(static_cast<double>(config.max_step), step_cont));
      }

      int k_prop = k_curr;
      if (!advance_continuous_rank(
              rank_position, step_cont, k_curr, valid_k, k_prop,
              sign_reversals == 0)) {
        break;
      }

      previous_grad = grad;
      k_curr = k_prop;
    }

    endpoint_k.push_back(k_curr);
  }

  std::vector<int> visited_k = cached_k;
  visited_k.reserve(cached_k.size() + endpoint_k.size());
  // Cached ranks already have hash membership. Only uncached endpoints need
  // another set; append them in their original first-occurrence order.
  VisitedCutSet uncached_endpoints(endpoint_k.size());
  for (int k : endpoint_k) {
    if (gradient_index.find(k).index == kNAInteger && uncached_endpoints.insert(k)) {
      visited_k.push_back(k);
    }
  }
  for (int k : visited_k) {
    double candidate_cost = node_split_binary_count_loss(prefix_pos, l, k, r);
    if (finite_number(candidate_cost) &&
        (!result.found || candidate_cost < result.split_sse - config.tol)) {
      result.found = true;
      result.split_index = k;
      result.threshold = split_midpoint(
          x_sorted[static_cast<std::size_t>(k - 1)],
          x_sorted[static_cast<std::size_t>(k)]);
      result.split_sse = candidate_cost;
    }
  }

  return result;
}

struct RegressionMoments {
  double origin = 0.0;
  double shifted_sum = 0.0;
  double shifted_sum_squares = 0.0;
  double mean = na_real();
  double sse = 0.0;
};

inline double shifted_sse(double shifted_sum,
                          double shifted_sum_squares,
                          int n) {
  if (n <= 0) return 0.0;
  double sse = shifted_sum_squares -
    (shifted_sum * shifted_sum) / static_cast<double>(n);
  double roundoff_tolerance = 64.0 * std::numeric_limits<double>::epsilon() *
    std::max(1.0, std::abs(shifted_sum_squares));
  if (sse < 0.0 && std::abs(sse) <= roundoff_tolerance) return 0.0;
  return sse;
}

template <typename Rows>
inline RegressionMoments indexed_regression_moments_data(
    const ForestData& data,
    const Rows& idx) {
  RegressionMoments out;
  int n = static_cast<int>(idx.size());
  if (n <= 0) {
    return out;
  }

  out.origin = data.y_value(idx.front());
  for (int row0 : idx) {
    double shifted = data.y_value(row0) - out.origin;
    out.shifted_sum += shifted;
    out.shifted_sum_squares += shifted * shifted;
  }
  out.mean = out.origin + out.shifted_sum / static_cast<double>(n);
  out.sse = shifted_sse(out.shifted_sum, out.shifted_sum_squares, n);
  return out;
}

template <typename Rows>
inline double indexed_binary_count_loss_data(const ForestData& data, const Rows& idx, double* mean_out = nullptr) {
  int n = static_cast<int>(idx.size());
  if (n <= 0) {
    if (mean_out != nullptr) *mean_out = na_real();
    return 0.0;
  }

  double pos = 0.0;
  for (int row0 : idx) {
    pos += data.y_value(row0);
  }

  if (mean_out != nullptr) {
    *mean_out = pos / static_cast<double>(n);
  }
  return binary_count_loss(pos, n);
}

inline double node_prediction_from_mean(double mu, bool classification) {
  return classification ? static_cast<double>(mu >= 0.5) : mu;
}

template <typename Rows>
inline BestSplitResult find_best_split_multidim_data(
    const ForestData& data,
    const Rows& idx,
    int mtry,
    double parent_sse,
    const SplitSearchConfig& config,
    bool classification,
    std::mt19937_64& rng,
    const RegressionMoments* supplied_regression_moments = nullptr) {
  BestSplitResult best;
  int n_node = static_cast<int>(idx.size());
  int p = data.p;

  if (config.min_leaf > n_node / 2 || p <= 0) return best;
  if (!finite_number(parent_sse) || parent_sse <= 1e-15) return best;
  if (mtry < 1) {
    throw std::invalid_argument("mtry must be at least 1.");
  }

  mtry = std::min(mtry, p);

  std::vector<int> candidate_features = sample_features_rng(p, mtry, rng);
  std::vector<std::pair<double, int> > sorted_rows;
  sorted_rows.reserve(static_cast<std::size_t>(n_node));
  std::vector<double> x_sorted(static_cast<std::size_t>(n_node));
  std::vector<double> prefix(static_cast<std::size_t>(n_node));
  double response_origin = 0.0;
  double node_sum_squares = 0.0;
  if (!classification) {
    RegressionMoments moments = supplied_regression_moments == nullptr ?
      indexed_regression_moments_data(data, idx) :
      *supplied_regression_moments;
    response_origin = moments.origin;
    node_sum_squares = moments.shifted_sum_squares;
  }

  for (int feature0 : candidate_features) {
    sorted_rows.clear();

    double first_x = na_real();
    bool constant_feature = true;

    for (int i = 0; i < n_node; ++i) {
      int row0 = idx[static_cast<std::size_t>(i)];
      double x_val = data.x_value(row0, feature0);

      if (i == 0) {
        first_x = x_val;
      } else if (x_val != first_x) {
        constant_feature = false;
      }

      sorted_rows.push_back(std::make_pair(x_val, row0));
    }

    if (constant_feature) continue;

    // Use row index as an explicit tie-break. The local rank window must not
    // depend on an implementation-defined permutation of equal feature values.
    std::sort(
        sorted_rows.begin(), sorted_rows.end(),
        [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
          if (a.first < b.first) return true;
          if (b.first < a.first) return false;
          return a.second < b.second;
        });

    double running = 0.0;
    for (int i = 0; i < n_node; ++i) {
      double y_val = data.y_value(sorted_rows[static_cast<std::size_t>(i)].second);
      x_sorted[static_cast<std::size_t>(i)] = sorted_rows[static_cast<std::size_t>(i)].first;
      running += classification ? y_val : y_val - response_origin;
      prefix[static_cast<std::size_t>(i)] = running;
    }

    SplitResult split = classification ?
      gd_split_sorted_binary_counts_decay_with_sampler(
          x_sorted, prefix, 1, n_node, config,
          [&rng](int n) { return sample_index_rng(n, rng); }, -1) :
      gd_split_sorted_decay_with_sampler(
          x_sorted, prefix, node_sum_squares, 1, n_node, config,
          [&rng](int n) { return sample_index_rng(n, rng); }, -1);

    if (!split.found) continue;

    int k = split.split_index;
    if (k < config.min_leaf || k > n_node - config.min_leaf) continue;

    double improvement = parent_sse - split.split_sse;
    if (finite_number(improvement) && improvement > best.improvement) {
      best.found = true;
      best.improvement = improvement;
      best.feature = feature0 + 1;
      best.threshold = split.threshold;
      best.split_index = split.split_index;
      best.split_sse = split.split_sse;

      best.left.resize(static_cast<std::size_t>(k));
      best.right.resize(static_cast<std::size_t>(n_node - k));

      for (int i = 0; i < k; ++i) {
        best.left[static_cast<std::size_t>(i)] = sorted_rows[static_cast<std::size_t>(i)].second;
      }
      for (int i = k; i < n_node; ++i) {
        best.right[static_cast<std::size_t>(i - k)] = sorted_rows[static_cast<std::size_t>(i)].second;
      }
    }
  }

  if (!best.found) return best;

  if (best.split_index < config.min_leaf || best.split_index > n_node - config.min_leaf ||
      static_cast<int>(best.left.size()) != best.split_index ||
      static_cast<int>(best.right.size()) != n_node - best.split_index ||
      best.left.size() + best.right.size() != static_cast<std::size_t>(n_node) ||
      best.left.size() < static_cast<std::size_t>(config.min_leaf) ||
      best.right.size() < static_cast<std::size_t>(config.min_leaf)) {
    throw std::runtime_error("C++ split search produced invalid child index sizes.");
  }

  if (best.feature == kNAInteger || best.feature < 1 || best.feature > p) {
    throw std::runtime_error("C++ split search produced a feature index outside X.");
  }
  if (!finite_number(best.threshold) || !finite_number(best.split_sse) ||
      !finite_number(best.improvement)) {
    throw std::runtime_error("C++ split search produced non-finite split metadata.");
  }

  return best;
}

// The gradient search inspects feature values only at selected ranks and ties.
struct OrderedFeatureValues {
  const ForestData& data;
  const int* rows;
  int feature;

  double operator[](std::size_t rank) const {
    return data.x_value(rows[rank], feature);
  }
};

// Alternative split-ordering engine. The gradient/exact split routines and
// their RNG calls are deliberately identical to find_best_split_multidim_data;
// only acquisition of each feature's sorted node rows differs.
inline BestSplitResult find_best_split_multidim_presorted_data(
    const ForestData& data,
    const std::vector<int>& sample,
    lightrf_routing::Range node,
    int depth,
    int parent_feature,
    const GlobalFeatureOrder& order,
    PresortedTreeWorkspace& workspace,
    int mtry,
    double parent_sse,
    const SplitSearchConfig& config,
    bool classification,
    std::mt19937_64& rng,
    const RegressionMoments& moments) {
  BestSplitResult best;
  const int n_node = node.size;
  int p = data.p;

  if (config.min_leaf > n_node / 2 || p <= 0) return best;
  if (!finite_number(parent_sse) || parent_sse <= 1e-15) return best;
  if (mtry < 1) {
    throw std::invalid_argument("mtry must be at least 1.");
  }

  mtry = std::min(mtry, p);

  std::vector<int> candidate_features = sample_features_rng(p, mtry, rng);
  auto& x_sorted = workspace.x_sorted;
  auto& prefix = workspace.prefix;
  // For large gradient-searched nodes the visited cuts are sparse.
  const bool read_feature_on_demand = n_node > 8192 && n_node > config.n_hybrid;
  if (!read_feature_on_demand) x_sorted.resize(n_node);
  prefix.resize(n_node);
  workspace.prepare_candidates(order, sample.data(), node, depth, candidate_features);
  double response_origin = 0.0;
  double node_sum_squares = 0.0;
  if (!classification) {
    response_origin = moments.origin;
    node_sum_squares = moments.shifted_sum_squares;
  }

  for (int feature0 : candidate_features) {
    const int* sorted = workspace.ordered_rows(order, sample.data(), node, feature0, parent_feature);
    const OrderedFeatureValues values{data, sorted, feature0};
    if (values[0] == values[n_node - 1]) continue;

    auto score = [&](const auto& feature_values) {
      auto sample_index = [&rng](int n) { return sample_index_rng(n, rng); };
      if (classification) {
        return gd_split_sorted_binary_counts_decay_with_sampler(
            feature_values, prefix, 1, n_node, config, sample_index, -1);
      }
      return gd_split_sorted_decay_with_sampler(
          feature_values, prefix, node_sum_squares, 1, n_node, config, sample_index, -1);
    };

    double running = 0.0;
    SplitResult split;
    if (read_feature_on_demand) {
      for (int i = 0; i < n_node; ++i) {
        const double y_val = data.y_value(sorted[i]);
        running += classification ? y_val : y_val - response_origin;
        prefix[i] = running;
      }
      split = score(values);
    } else {
      for (int i = 0; i < n_node; ++i) {
        const double y_val = data.y_value(sorted[i]);
        x_sorted[i] = values[i];
        running += classification ? y_val : y_val - response_origin;
        prefix[i] = running;
      }
      split = score(x_sorted);
    }

    if (!split.found) continue;

    int k = split.split_index;
    if (k < config.min_leaf || k > n_node - config.min_leaf) continue;

    double improvement = parent_sse - split.split_sse;
    if (finite_number(improvement) && improvement > best.improvement) {
      best.found = true;
      best.improvement = improvement;
      best.feature = feature0 + 1;
      best.threshold = split.threshold;
      best.split_index = split.split_index;
      best.split_sse = split.split_sse;

      workspace.keep_candidate_order(node, feature0, parent_feature);
    }
  }

  if (!best.found) return best;

  if (best.split_index < config.min_leaf || best.split_index > n_node - config.min_leaf) {
    throw std::runtime_error("C++ presorted split search produced invalid child index sizes.");
  }
  if (best.feature == kNAInteger || best.feature < 1 || best.feature > p) {
    throw std::runtime_error("C++ presorted split search produced a feature index outside X.");
  }
  if (!finite_number(best.threshold) || !finite_number(best.split_sse) ||
      !finite_number(best.improvement)) {
    throw std::runtime_error("C++ presorted split search produced non-finite split metadata.");
  }

  return best;
}

inline int add_packed_node(
    PackedTree& tree,
    bool leaf,
    int feature_id,
    double threshold_value,
    double prediction_value,
    double probability_value,
    int depth) {
  tree.feature.push_back(leaf ? 0 : feature_id);
  tree.threshold.push_back(leaf ? na_real() : threshold_value);
  tree.left.push_back(0);
  tree.right.push_back(0);
  tree.prediction.push_back(prediction_value);
  tree.probability.push_back(probability_value);
  tree.is_leaf.push_back(leaf ? 1 : 0);
  tree.max_depth = std::max(tree.max_depth, depth);
  if (leaf) {
    ++tree.leaf_count;
    tree.leaf_depth_sum += static_cast<std::int64_t>(depth);
  }
  return tree.size();
}

inline int grow_packed_tree_multidim_data(
    const ForestData& data,
    std::vector<int>& sample,
    int depth,
    double max_depth,
    int min_leaf,
    double min_improvement,
    int mtry,
    const SplitSearchConfig& config,
    bool classification,
    PackedTree& tree,
    std::mt19937_64& rng,
    const GlobalFeatureOrder* order,
    PresortedTreeWorkspace* workspace) {
  struct PendingNode {
    lightrf_routing::Range range;
    int parent_feature;
    int node_depth;
    int parent_id;
    bool is_left_child;
  };

  if (order) workspace->start_tree(data.n, data.p, sample);
  std::vector<PendingNode> pending;
  pending.push_back(PendingNode{{0, static_cast<int>(sample.size())}, -1, depth, 0, false});
  int root_id = 0;

  // Left-before-right traversal preserves the split-search RNG stream.
  while (!pending.empty()) {
    const PendingNode current = pending.back();
    pending.pop_back();

    const auto range = current.range;
    const int n_node = range.size;
    const NodeRows rows{sample.data() + range.begin, n_node};
    double mu = na_real();
    RegressionMoments regression_moments;
    double parent_sse = 0.0;
    if (classification) {
      parent_sse = indexed_binary_count_loss_data(data, rows, &mu);
    } else {
      regression_moments = indexed_regression_moments_data(data, rows);
      mu = regression_moments.mean;
      parent_sse = regression_moments.sse;
    }
    double pred = node_prediction_from_mean(mu, classification);
    double prob = classification ? mu : na_real();
    bool depth_limited = finite_number(max_depth) &&
      current.node_depth >= static_cast<int>(max_depth);

    bool make_leaf = min_leaf > n_node / 2 || depth_limited ||
      !finite_number(parent_sse) || parent_sse <= 1e-15;
    BestSplitResult split;
    if (!make_leaf) {
      if (order) {
        split = find_best_split_multidim_presorted_data(
            data, sample, range, current.node_depth, current.parent_feature,
            *order, *workspace, mtry, parent_sse,
            config, classification, rng,
            regression_moments);
      } else {
        split = find_best_split_multidim_data(
            data, rows, mtry, parent_sse, config, classification, rng,
            classification ? nullptr : &regression_moments);
      }
      make_leaf = !split.found || !finite_number(split.improvement) ||
        split.improvement < min_improvement;
    }

    int node_id = make_leaf ?
      add_packed_node(
          tree, true, 0, na_real(), pred, prob, current.node_depth) :
      add_packed_node(
          tree, false, split.feature, split.threshold, pred, prob,
          current.node_depth);

    if (current.parent_id == 0) {
      root_id = node_id;
    } else if (current.is_left_child) {
      tree.left[static_cast<std::size_t>(current.parent_id - 1)] = node_id;
    } else {
      tree.right[static_cast<std::size_t>(current.parent_id - 1)] = node_id;
    }

    if (!make_leaf) {
      if (!tree.impurity_importance.empty()) {
        tree.impurity_importance[static_cast<std::size_t>(split.feature - 1)] +=
          split.improvement * (classification ? 2.0 : 1.0);
      }
      const int feature = split.feature - 1;
      const int left_size = split.split_index;
      if (order) {
        workspace->route_split(sample.data(), range, current.node_depth, node_id, feature,
                         current.parent_feature, left_size);
      } else {
        std::copy(split.left.begin(), split.left.end(), sample.begin() + range.begin);
        std::copy(split.right.begin(), split.right.end(), sample.begin() + range.begin + left_size);
      }
      pending.push_back(PendingNode{
          {range.begin + left_size, n_node - left_size}, feature, current.node_depth + 1, node_id, false});
      pending.push_back(PendingNode{
          {range.begin, left_size}, feature, current.node_depth + 1, node_id, true});
    }
  }

  return root_id;
}

inline std::vector<int> bootstrap_sample_indices_data(
    int n,
    int sample_size,
    bool replace,
    std::mt19937_64& rng) {
  std::vector<int> out(static_cast<std::size_t>(sample_size));
  if (replace) {
    for (int i = 0; i < sample_size; ++i) {
      out[static_cast<std::size_t>(i)] = sample_index_rng(n, rng);
    }
    return out;
  }

  std::vector<int> pool(static_cast<std::size_t>(n));
  std::iota(pool.begin(), pool.end(), 0);
  for (int i = 0; i < sample_size; ++i) {
    int j = i + sample_index_rng(n - i, rng);
    std::swap(pool[static_cast<std::size_t>(i)], pool[static_cast<std::size_t>(j)]);
    out[static_cast<std::size_t>(i)] = pool[static_cast<std::size_t>(i)];
  }
  return out;
}

inline TreeFitResult fit_one_packed_tree_data(
    const ForestData& data,
    std::uint64_t seed,
    const ForestFitOptions& options,
    const GlobalFeatureOrder* global_order = nullptr,
    PresortedTreeWorkspace* presorted_workspace = nullptr) {
  TreeFitResult result;
  try {
    if (options.collect_impurity) {
      result.tree.impurity_importance.assign(static_cast<std::size_t>(data.p), 0.0);
    }
    std::mt19937_64 rng(seed);
    std::vector<int> sample = bootstrap_sample_indices_data(
        data.n, options.sample_size, options.replace, rng);
    if (options.presort_features && (!global_order || !presorted_workspace)) {
      throw std::invalid_argument("Presorted fitting requires global and worker feature orders.");
    }
    // Diagnostics need the bootstrap in draw order, before growing mutates its membership ranges.
    if (options.keep_inbag_samples) result.sample = sample;
    grow_packed_tree_multidim_data(
        data, sample, 0, options.max_depth, options.min_leaf,
        options.min_improvement, options.mtry, options.split,
        options.classification, result.tree, rng, options.presort_features ? global_order : nullptr, presorted_workspace);
    result.success = true;
  } catch (const std::exception& e) {
    result.error = e.what();
  } catch (...) {
    result.error = "Unknown error while growing C++ tree.";
  }
  return result;
}

inline void validate_data_and_options(const ForestData& data, ForestFitOptions& options) {
  if (data.n <= 0 || data.p <= 0) {
    throw std::invalid_argument("X must have at least one row and one column.");
  }
  if (static_cast<int>(data.y.size()) != data.n) {
    throw std::invalid_argument("length(y) must equal nrow(X).");
  }
  std::size_t expected_x_size = static_cast<std::size_t>(data.n) *
    static_cast<std::size_t>(data.p);
  if (data.x.size() != expected_x_size) {
    throw std::invalid_argument("X storage size must equal nrow(X) * ncol(X).");
  }
  if (options.n_trees <= 0) {
    throw std::invalid_argument("n_trees must be positive.");
  }
  if (options.sample_size <= 0) {
    throw std::invalid_argument("sample_size must be positive.");
  }
  if (!options.replace && options.sample_size > data.n) {
    throw std::invalid_argument("sample_size cannot exceed nrow(X) when replace is false.");
  }
  if (options.min_leaf < 1) {
    throw std::invalid_argument("min_leaf must be at least 1.");
  }
  if (options.min_improvement < 0.0 || !finite_number(options.min_improvement)) {
    throw std::invalid_argument("min_improvement must be a finite non-negative value.");
  }
  if (missing_number(options.max_depth) ||
      options.max_depth == -std::numeric_limits<double>::infinity() ||
      (finite_number(options.max_depth) &&
       (options.max_depth < 0.0 || options.max_depth != std::floor(options.max_depth) ||
        options.max_depth > static_cast<double>(std::numeric_limits<int>::max())))) {
    throw std::invalid_argument("max_depth must be a non-negative integer or positive infinity.");
  }
  if (options.num_threads < 1) {
    throw std::invalid_argument("num_threads must be at least 1.");
  }
  if (options.mtry < 1) {
    throw std::invalid_argument("mtry must be at least 1.");
  }

  options.mtry = std::min(options.mtry, data.p);
  options.split.min_leaf = options.min_leaf;
  check_split_config(options.split);

  for (double y_val : data.y) {
    if (!finite_number(y_val)) {
      throw std::invalid_argument("y must contain only finite, non-missing values.");
    }
    if (options.classification && !(y_val == 0.0 || y_val == 1.0)) {
      throw std::invalid_argument("classification y must contain only 0/1 values.");
    }
  }
  for (double x_val : data.x) {
    if (!finite_number(x_val)) {
      throw std::invalid_argument("X must contain only finite, non-missing values.");
    }
  }
  if (static_cast<int>(options.tree_seeds.size()) != options.n_trees) {
    throw std::invalid_argument("tree_seeds must contain one seed per tree.");
  }
}

inline ForestFit fit_gradient_forest(const ForestData& data, ForestFitOptions options) {
  validate_data_and_options(data, options);

  GlobalFeatureOrder global_order;
  const GlobalFeatureOrder* global_order_ptr = nullptr;
  if (options.presort_features) {
    global_order = lightrf_routing::presort(data, options.sample_size);
    global_order_ptr = &global_order;
  }

  std::vector<TreeFitResult> results(static_cast<std::size_t>(options.n_trees));
  int workers = std::max(1, std::min(options.num_threads, options.n_trees));

  if (workers == 1) {
    PresortedTreeWorkspace presorted_workspace;
    for (int b = 0; b < options.n_trees; ++b) {
      results[static_cast<std::size_t>(b)] = fit_one_packed_tree_data(
          data, options.tree_seeds[static_cast<std::size_t>(b)], options,
          global_order_ptr, options.presort_features ? &presorted_workspace : nullptr);
      if (!results[static_cast<std::size_t>(b)].success) {
        throw std::runtime_error("C++ forest tree " + std::to_string(b + 1) +
                                 " failed: " + results[static_cast<std::size_t>(b)].error);
      }
    }
  } else {
    std::atomic<int> next_tree(0);
    std::vector<std::thread> threads;
    threads.reserve(static_cast<std::size_t>(workers));

    for (int worker = 0; worker < workers; ++worker) {
      threads.emplace_back([&]() {
        PresortedTreeWorkspace presorted_workspace;
        while (true) {
          int b = next_tree.fetch_add(1);
          if (b >= options.n_trees) break;
          results[static_cast<std::size_t>(b)] = fit_one_packed_tree_data(
              data, options.tree_seeds[static_cast<std::size_t>(b)], options,
              global_order_ptr,
              options.presort_features ? &presorted_workspace : nullptr);
        }
      });
    }
    for (std::thread& thread : threads) {
      thread.join();
    }
    for (int b = 0; b < options.n_trees; ++b) {
      if (!results[static_cast<std::size_t>(b)].success) {
        throw std::runtime_error("C++ forest tree " + std::to_string(b + 1) +
                                 " failed: " + results[static_cast<std::size_t>(b)].error);
      }
    }
  }

  ForestFit fit;
  fit.packed_trees.resize(static_cast<std::size_t>(options.n_trees));
  if (options.keep_inbag_samples) {
    fit.inbag_samples.resize(static_cast<std::size_t>(options.n_trees));
  }
  if (options.collect_impurity) {
    fit.variable_importance.assign(static_cast<std::size_t>(data.p), 0.0);
  }

  for (int b = 0; b < options.n_trees; ++b) {
    TreeFitResult& result = results[static_cast<std::size_t>(b)];
    fit.packed_trees[static_cast<std::size_t>(b)] = std::move(result.tree);
    if (options.keep_inbag_samples) {
      fit.inbag_samples[static_cast<std::size_t>(b)] = std::move(result.sample);
    }
    const PackedTree& tree = fit.packed_trees[static_cast<std::size_t>(b)];
    if (options.collect_impurity) {
      for (int j = 0; j < data.p; ++j) {
        fit.variable_importance[static_cast<std::size_t>(j)] +=
          tree.impurity_importance[static_cast<std::size_t>(j)];
      }
    }
  }

  for (double& value : fit.variable_importance) value /= options.n_trees;

  return fit;
}

inline void validate_tree(const PackedTree& tree) {
  int n_nodes = tree.size();
  if (n_nodes <= 0 ||
      static_cast<int>(tree.feature.size()) != n_nodes ||
      static_cast<int>(tree.threshold.size()) != n_nodes ||
      static_cast<int>(tree.left.size()) != n_nodes ||
      static_cast<int>(tree.right.size()) != n_nodes ||
      static_cast<int>(tree.prediction.size()) != n_nodes ||
      static_cast<int>(tree.probability.size()) != n_nodes) {
    throw std::invalid_argument("Packed tree arrays must be non-empty and have the same length.");
  }

  std::vector<int> parent_count(static_cast<std::size_t>(n_nodes), 0);
  for (int node = 0; node < n_nodes; ++node) {
    std::size_t pos = static_cast<std::size_t>(node);
    if (tree.is_leaf[pos] != 0 && tree.is_leaf[pos] != 1) {
      throw std::invalid_argument("Packed tree is_leaf values must be 0 or 1.");
    }
    if (!finite_number(tree.prediction[pos])) {
      throw std::invalid_argument("Packed tree predictions must be finite.");
    }
    if (!missing_number(tree.probability[pos]) && !finite_number(tree.probability[pos])) {
      throw std::invalid_argument("Packed tree probabilities must be finite or missing.");
    }
    if (finite_number(tree.probability[pos]) &&
        (tree.probability[pos] < 0.0 || tree.probability[pos] > 1.0)) {
      throw std::invalid_argument("Packed tree probabilities must lie in [0, 1].");
    }

    if (tree.is_leaf[pos] == 1) {
      if (tree.feature[pos] != 0 || tree.left[pos] != 0 || tree.right[pos] != 0) {
        throw std::invalid_argument("Packed tree leaves must have zero feature and child links.");
      }
      continue;
    }

    if (tree.feature[pos] < 1 || !finite_number(tree.threshold[pos]) ||
        tree.left[pos] < 1 || tree.left[pos] > n_nodes ||
        tree.right[pos] < 1 || tree.right[pos] > n_nodes) {
      throw std::invalid_argument("Packed tree contains invalid internal-node metadata.");
    }
    ++parent_count[static_cast<std::size_t>(tree.left[pos] - 1)];
    ++parent_count[static_cast<std::size_t>(tree.right[pos] - 1)];
  }
  if (parent_count.front() != 0 ||
      std::any_of(parent_count.begin() + 1, parent_count.end(), [](int count) {
        return count != 1;
      })) {
    throw std::invalid_argument("Packed tree must have one root and exactly one parent per non-root node.");
  }

  // Validate reachability and cycles before prediction threads are launched so
  // malformed external packed trees raise normally instead of terminating from
  // an exception inside a worker thread.
  std::vector<unsigned char> state(static_cast<std::size_t>(n_nodes), 0);
  std::vector<std::pair<int, bool> > stack;
  stack.push_back(std::make_pair(0, false));
  while (!stack.empty()) {
    int node = stack.back().first;
    bool exiting = stack.back().second;
    stack.pop_back();
    std::size_t pos = static_cast<std::size_t>(node);

    if (exiting) {
      state[pos] = 2;
      continue;
    }
    if (state[pos] == 1) {
      throw std::invalid_argument("Packed tree contains a cycle.");
    }
    if (state[pos] == 2) continue;

    state[pos] = 1;
    stack.push_back(std::make_pair(node, true));
    if (tree.is_leaf[pos] != 1) {
      stack.push_back(std::make_pair(tree.right[pos] - 1, false));
      stack.push_back(std::make_pair(tree.left[pos] - 1, false));
    }
  }
  if (std::find(state.begin(), state.end(), static_cast<unsigned char>(0)) != state.end()) {
    throw std::invalid_argument("Packed tree contains unreachable nodes.");
  }
}

inline void validate_prediction_input(const double* x, int n, int p) {
  if (n < 0 || p < 1) {
    throw std::invalid_argument("Prediction X must have non-negative rows and at least one column.");
  }
  if (n > 0 && x == nullptr) {
    throw std::invalid_argument("Prediction X pointer cannot be null when n is positive.");
  }
}

inline void validate_tree_features(const PackedTree& tree, int p) {
  for (std::size_t node = 0; node < tree.is_leaf.size(); ++node) {
    if (tree.is_leaf[node] != 1 && tree.feature[node] > p) {
      throw std::invalid_argument("Packed tree references a feature outside prediction X.");
    }
  }
}

inline double predict_packed_tree_row(
    const double* x_row,
    int p,
    const PackedTree& tree) {
  int node = 0;
  int guard = 0;
  int n_nodes = tree.size();

  while (tree.is_leaf[static_cast<std::size_t>(node)] != 1) {
    if (++guard > n_nodes) {
      throw std::runtime_error("Packed tree contains a cycle or invalid child links.");
    }

    int feature0 = tree.feature[static_cast<std::size_t>(node)] - 1;
    if (feature0 < 0 || feature0 >= p) {
      throw std::runtime_error("Packed tree references a feature outside X.");
    }

    double val = x_row[static_cast<std::size_t>(feature0)];
    if (missing_number(val)) {
      return tree.prediction[static_cast<std::size_t>(node)];
    }

    int next = (val <= tree.threshold[static_cast<std::size_t>(node)]) ?
      tree.left[static_cast<std::size_t>(node)] :
      tree.right[static_cast<std::size_t>(node)];
    node = next - 1;

    if (node < 0 || node >= n_nodes) {
      throw std::runtime_error("Packed tree contains an invalid child link.");
    }
  }

  return tree.prediction[static_cast<std::size_t>(node)];
}

struct ForestDiagnostics {
  std::vector<double> predictions;
  std::vector<int> counts;
  std::vector<double> variable_importance;
};

// Read one substituted feature without copying or modifying the training row.
// The caller validates trees before launching workers.
inline double predict_packed_tree_row_permuted(
    const double* x_row,
    const PackedTree& tree,
    int permuted_feature,
    double permuted_value) {
  int node = 0;
  while (tree.is_leaf[static_cast<std::size_t>(node)] != 1) {
    std::size_t pos = static_cast<std::size_t>(node);
    int feature = tree.feature[pos] - 1;
    double value = feature == permuted_feature ? permuted_value : x_row[feature];
    if (missing_number(value)) return tree.prediction[pos];
    node = (value <= tree.threshold[pos] ? tree.left[pos] : tree.right[pos]) - 1;
  }
  return tree.prediction[static_cast<std::size_t>(node)];
}

inline ForestDiagnostics forest_diagnostics(
    const ForestData& data,
    const std::vector<PackedTree>& trees,
    const std::vector<std::vector<int> >& inbag,
    bool classification = false,
    bool oob = true,
    bool permutation = false,
    std::uint64_t seed = 1,
    int num_threads = 1) {
  const int n_trees = static_cast<int>(trees.size());
  if (data.n <= 0 || data.p <= 0 ||
      data.x.size() != static_cast<std::size_t>(data.n) * data.p ||
      data.y.size() != static_cast<std::size_t>(data.n)) {
    throw std::invalid_argument("OOB diagnostics require matching, non-empty X and y.");
  }
  if (n_trees == 0 || inbag.size() != trees.size()) {
    throw std::invalid_argument("inbag must contain one sample-index vector per tree.");
  }
  if (num_threads < 1) {
    throw std::invalid_argument("num_threads must be at least 1.");
  }
  for (double value : data.x) {
    if (!finite_number(value)) {
      throw std::invalid_argument("OOB training X must contain only finite, non-missing values.");
    }
  }
  for (double value : data.y) {
    if (!finite_number(value) || (classification && value != 0.0 && value != 1.0)) {
      throw std::invalid_argument("OOB y must be finite and, for classification, encoded as 0/1.");
    }
  }
  for (int b = 0; b < n_trees; ++b) {
    const PackedTree& tree = trees[static_cast<std::size_t>(b)];
    validate_tree(tree);
    validate_tree_features(tree, data.p);
    if (classification) {
      for (double value : tree.prediction) {
        if (value != 0.0 && value != 1.0) {
          throw std::invalid_argument("Classification trees must contain hard 0/1 predictions.");
        }
      }
    }
    for (int row : inbag[static_cast<std::size_t>(b)]) {
      if (row < 0 || row >= data.n) {
        throw std::invalid_argument("inbag contains row indices outside X/y.");
      }
    }
  }

  ForestDiagnostics result;
  result.predictions.assign(static_cast<std::size_t>(data.n), 0.0);
  result.counts.assign(static_cast<std::size_t>(data.n), 0);
  if (permutation) result.variable_importance.assign(static_cast<std::size_t>(data.p), 0.0);

  struct TreeDiagnostics {
    std::vector<int> rows;
    std::vector<double> predictions;
    std::vector<double> importance;
  };
  auto compute_tree = [&](int b) {
    TreeDiagnostics diagnostic;
    if (!oob && !permutation) return diagnostic;
    std::vector<unsigned char> present(static_cast<std::size_t>(data.n), 0);
    for (int row : inbag[static_cast<std::size_t>(b)]) present[static_cast<std::size_t>(row)] = 1;
    for (int i = 0; i < data.n; ++i) {
      if (!present[static_cast<std::size_t>(i)]) diagnostic.rows.push_back(i);
    }
    if (diagnostic.rows.empty()) return diagnostic;
    const PackedTree& tree = trees[static_cast<std::size_t>(b)];
    if (oob) diagnostic.predictions.reserve(diagnostic.rows.size());
    double base_loss = 0.0;
    for (int row : diagnostic.rows) {
      const double* x_row = data.x.data() + static_cast<std::size_t>(row) * data.p;
      double prediction = predict_packed_tree_row(x_row, data.p, tree);
      if (oob) diagnostic.predictions.push_back(prediction);
      if (permutation) {
        double residual = data.y[static_cast<std::size_t>(row)] - prediction;
        base_loss += classification ? (residual != 0.0 ? 1.0 : 0.0) : residual * residual;
      }
    }
    if (!permutation) return diagnostic;

    diagnostic.importance.assign(static_cast<std::size_t>(data.p), 0.0);
    std::vector<unsigned char> used(static_cast<std::size_t>(data.p), 0);
    for (int feature : tree.feature) {
      if (feature > 0) used[static_cast<std::size_t>(feature - 1)] = 1;
    }
    // SplitMix64 mixes the user seed and tree index without consuming training
    // RNG state or depending on worker scheduling.
    std::uint64_t mixed = seed + 0x9e3779b97f4a7c15ULL * (static_cast<std::uint64_t>(b) + 1);
    mixed = (mixed ^ (mixed >> 30)) * 0xbf58476d1ce4e5b9ULL;
    mixed = (mixed ^ (mixed >> 27)) * 0x94d049bb133111ebULL;
    std::mt19937_64 rng(mixed ^ (mixed >> 31));
    std::vector<int> permuted_rows;
    for (int j = 0; j < data.p; ++j) {
      if (!used[static_cast<std::size_t>(j)]) continue;
      permuted_rows = diagnostic.rows;
      std::shuffle(permuted_rows.begin(), permuted_rows.end(), rng);
      double permuted_loss = 0.0;
      for (std::size_t i = 0; i < diagnostic.rows.size(); ++i) {
        int row = diagnostic.rows[i];
        const double* x_row = data.x.data() + static_cast<std::size_t>(row) * data.p;
        double prediction = predict_packed_tree_row_permuted(
            x_row, tree, j, data.x_value(permuted_rows[i], j));
        double residual = data.y[static_cast<std::size_t>(row)] - prediction;
        permuted_loss += classification ? (residual != 0.0 ? 1.0 : 0.0) : residual * residual;
      }
      diagnostic.importance[static_cast<std::size_t>(j)] =
        (permuted_loss - base_loss) / static_cast<double>(diagnostic.rows.size());
    }
    return diagnostic;
  };

  // Workers retain only one tree's OOB rows and predictions each. Reduction in
  // tree order gives identical floating-point results for all thread counts.
  int next_reduce = 0;
  int trees_with_oob = 0;
  std::atomic<int> next_tree(0);
  std::mutex reduction_mutex;
  std::condition_variable reduction_ready;
  std::vector<std::exception_ptr> errors(static_cast<std::size_t>(n_trees));
  auto work = [&]() {
    while (true) {
      int b = next_tree.fetch_add(1);
      if (b >= n_trees) break;
      TreeDiagnostics diagnostic;
      try {
        diagnostic = compute_tree(b);
      } catch (...) {
        errors[static_cast<std::size_t>(b)] = std::current_exception();
      }
      std::unique_lock<std::mutex> lock(reduction_mutex);
      reduction_ready.wait(lock, [&]() { return next_reduce == b; });
      if (!errors[static_cast<std::size_t>(b)] && !diagnostic.rows.empty()) {
        ++trees_with_oob;
        if (oob) {
          for (std::size_t i = 0; i < diagnostic.rows.size(); ++i) {
            std::size_t row = static_cast<std::size_t>(diagnostic.rows[i]);
            result.predictions[row] += diagnostic.predictions[i];
            ++result.counts[row];
          }
        }
        if (permutation) {
          for (int j = 0; j < data.p; ++j) {
            result.variable_importance[static_cast<std::size_t>(j)] +=
              diagnostic.importance[static_cast<std::size_t>(j)];
          }
        }
      }
      ++next_reduce;
      lock.unlock();
      reduction_ready.notify_all();
    }
  };

  int workers = std::min(num_threads, n_trees);
  if (workers == 1) {
    work();
  } else {
    std::vector<std::thread> threads;
    threads.reserve(static_cast<std::size_t>(workers));
    try {
      for (int worker = 0; worker < workers; ++worker) threads.emplace_back(work);
    } catch (...) {
      for (std::thread& thread : threads) thread.join();
      throw;
    }
    for (std::thread& thread : threads) thread.join();
  }
  for (const std::exception_ptr& error : errors) {
    if (error) std::rethrow_exception(error);
  }
  for (int i = 0; i < data.n; ++i) {
    std::size_t row = static_cast<std::size_t>(i);
    result.predictions[row] = result.counts[row] > 0 ?
      result.predictions[row] / result.counts[row] : na_real();
  }
  for (double& value : result.variable_importance) {
    value = trees_with_oob > 0 ? value / trees_with_oob : na_real();
  }
  return result;
}

inline std::vector<double> predict_packed_forest_mean(
    const double* x,
    int n,
    int p,
    const std::vector<PackedTree>& trees,
    int num_threads = 1) {
  validate_prediction_input(x, n, p);
  int n_trees = static_cast<int>(trees.size());
  if (n_trees <= 0) {
    throw std::invalid_argument("trees must contain at least one packed tree.");
  }
  if (num_threads < 1) {
    throw std::invalid_argument("num_threads must be at least 1.");
  }
  for (const PackedTree& tree : trees) {
    validate_tree(tree);
    validate_tree_features(tree, p);
  }

  std::vector<double> out(static_cast<std::size_t>(n));
  if (n == 0) return out;

  int workers = std::max(1, std::min(num_threads, n));
  double scale = 1.0 / static_cast<double>(n_trees);

  auto work_range = [&](int begin, int end) {
    for (int i = begin; i < end; ++i) {
      double sum = 0.0;
      const double* x_row = x + static_cast<std::size_t>(i) * static_cast<std::size_t>(p);
      for (const PackedTree& tree : trees) {
        sum += predict_packed_tree_row(x_row, p, tree);
      }
      out[static_cast<std::size_t>(i)] = sum * scale;
    }
  };

  if (workers == 1) {
    work_range(0, n);
    return out;
  }

  std::vector<std::thread> threads;
  threads.reserve(static_cast<std::size_t>(workers));
  for (int worker = 0; worker < workers; ++worker) {
    int begin = static_cast<int>((static_cast<long long>(n) * worker) / workers);
    int end = static_cast<int>((static_cast<long long>(n) * (worker + 1)) / workers);
    threads.emplace_back(work_range, begin, end);
  }
  for (std::thread& thread : threads) thread.join();
  return out;
}

inline std::vector<double> predict_packed_forest_all(
    const double* x,
    int n,
    int p,
    const std::vector<PackedTree>& trees,
    int num_threads = 1) {
  validate_prediction_input(x, n, p);
  int n_trees = static_cast<int>(trees.size());
  if (n_trees <= 0) {
    throw std::invalid_argument("trees must contain at least one packed tree.");
  }
  if (num_threads < 1) {
    throw std::invalid_argument("num_threads must be at least 1.");
  }
  for (const PackedTree& tree : trees) {
    validate_tree(tree);
    validate_tree_features(tree, p);
  }

  std::vector<double> out(static_cast<std::size_t>(n) * static_cast<std::size_t>(n_trees));
  if (n == 0) return out;

  int workers = std::max(1, std::min(num_threads, n_trees));
  auto work_tree = [&](int b) {
    const PackedTree& tree = trees[static_cast<std::size_t>(b)];
    for (int i = 0; i < n; ++i) {
      out[static_cast<std::size_t>(i) * static_cast<std::size_t>(n_trees) +
          static_cast<std::size_t>(b)] = predict_packed_tree_row(
            x + static_cast<std::size_t>(i) * static_cast<std::size_t>(p),
            p, tree);
    }
  };

  if (workers == 1) {
    for (int b = 0; b < n_trees; ++b) work_tree(b);
    return out;
  }

  std::atomic<int> next_tree(0);
  std::vector<std::thread> threads;
  threads.reserve(static_cast<std::size_t>(workers));
  for (int worker = 0; worker < workers; ++worker) {
    threads.emplace_back([&]() {
      while (true) {
        int b = next_tree.fetch_add(1);
        if (b >= n_trees) break;
        work_tree(b);
      }
    });
  }
  for (std::thread& thread : threads) thread.join();
  return out;
}

}  // namespace gradient_rf
