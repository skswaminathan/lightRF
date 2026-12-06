// Copyright (C) 2026 Shreyas Swaminathan
// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace lightrf_routing {

struct Range {
  int begin, size;
  int end() const { return begin + size; }
  bool contains(Range other) const { return begin <= other.begin && other.end() <= end(); }
};

struct NodeRows {
  const int* first;
  int count;
  const int* begin() const { return first; }
  const int* end() const { return first + count; }
  int front() const { return *first; }
  int operator[](std::size_t i) const { return first[i]; }
  int size() const { return count; }
};

// Bound private sorted views independently of the training set size. Larger
// nodes use scratch for the currently sampled feature and the incumbent.
inline int cached_rows_per_feature(int p) {
  constexpr int worker_bytes = 32 * 1024 * 1024;
  return (worker_bytes / static_cast<int>(sizeof(int))) / p;
}

inline bool use_bootstrap_counts(int sample_size, int n) {
  return static_cast<std::int64_t>(sample_size) * 4 >= n;
}

struct FeatureOrder {
  int n = 0;
  std::vector<int> rows;
  std::vector<int> ranks;
};

template <typename Data>
FeatureOrder presort(const Data& data, int sample_size) {
  FeatureOrder order{data.n, {}, {}};
  const auto n = static_cast<std::size_t>(data.n);
  if (n > order.rows.max_size() / static_cast<std::size_t>(data.p)) {
    throw std::length_error("Feature-order dimensions exceed addressable storage.");
  }
  order.rows.resize(n * data.p);
  // A dense root that fits the view cache can always use the forward order.
  // Sparse samples and larger trees also need row-to-rank lookup.
  if (sample_size > cached_rows_per_feature(data.p) || !use_bootstrap_counts(sample_size, data.n)) {
    order.ranks.resize(order.rows.size());
  }
  std::vector<std::pair<double, int>> column(n);
  for (int feature = 0; feature < data.p; ++feature) {
    for (int row = 0; row < data.n; ++row) column[row] = {data.x_value(row, feature), row};
    // The row ID breaks ties exactly as in the node-local split search.
    std::sort(column.begin(), column.end());
    const std::size_t offset = static_cast<std::size_t>(feature) * n;
    for (int rank = 0; rank < data.n; ++rank) {
      const int row = column[rank].second;
      order.rows[offset + rank] = row;
      if (!order.ranks.empty()) order.ranks[offset + row] = rank;
    }
  }
  return order;
}

struct Boundary {
  Range parent;
  int left_size, node_id;
};

struct FeatureView {
  std::uint64_t generation = 0;
  std::vector<int> rows;
  // A stamp identifies the actual ancestor, including after a DFS backtrack.
  std::vector<int> refined;
};

struct Workspace {
  int sample_size = 0, view_limit = 0, base_depth = 0;
  Range base{-1, 0};
  std::uint64_t generation = 0;
  std::vector<FeatureView> views;
  std::vector<Boundary> levels;
  std::vector<int> first_level, count, scratch, candidate, winner;
  std::vector<std::uint64_t> marked;
  std::vector<double> x_sorted, prefix;

  void start_tree(int n, int p, const std::vector<int>& sample) {
    sample_size = static_cast<int>(sample.size());
    view_limit = cached_rows_per_feature(p);
    base = {-1, 0};
    views.resize(p);
    if (use_bootstrap_counts(sample_size, n)) {
      count.assign(n, 0);
      for (int row : sample) ++count[row];
    } else {
      count.clear();
    }
    marked.clear();
  }

  // Sort the forest's integer ranks, retaining duplicate bootstrap occurrences.
  void sort_ranks(std::vector<int>& ranks, int max_rank) {
    if (ranks.size() < 256) {
      std::sort(ranks.begin(), ranks.end());
      return;
    }
    if (scratch.size() < ranks.size()) scratch.resize(ranks.size());
    int* input = ranks.data();
    int* output = scratch.data();
    for (unsigned shift = 0; shift < 31 && (static_cast<unsigned>(max_rank) >> shift); shift += 8) {
      int next[256] = {};
      for (std::size_t i = 0; i < ranks.size(); ++i) ++next[(input[i] >> shift) & 255];
      int start = 0;
      for (int& count_in_bin : next) {
        const int length = count_in_bin;
        count_in_bin = start;
        start += length;
      }
      for (std::size_t i = 0; i < ranks.size(); ++i) {
        const int rank = input[i];
        output[next[(rank >> shift) & 255]++] = rank;
      }
      std::swap(input, output);
    }
    if (input != ranks.data()) std::copy_n(input, ranks.size(), ranks.data());
  }

  void order_rows(const FeatureOrder& order, const int* sample, Range range,
                  int feature, std::vector<int>& output) {
    const std::size_t offset = static_cast<std::size_t>(feature) * order.n;
    const int* by_rank = order.rows.data() + offset;
    output.resize(range.size);
    if (range.size == sample_size && !count.empty()) {
      int out = 0;
      for (int rank = 0; rank < order.n; ++rank) {
        const int row = by_rank[rank];
        for (int copy = 0; copy < count[row]; ++copy) output[out++] = row;
      }
    } else {
      const int* by_row = order.ranks.data() + offset;
      for (int i = 0; i < range.size; ++i) output[i] = by_row[sample[range.begin + i]];
      sort_ranks(output, order.n - 1);
      for (int& rank : output) rank = by_rank[rank];
    }
  }

  // Refine a split-search view only if a descendant sampled this feature.
  // The membership bitmap denotes the smaller child of this one ancestor.
  void refine(FeatureView& view, const Boundary& boundary, bool marked_left) {
    int* rows = view.rows.data() + (boundary.parent.begin - base.begin);
    int left = 0, right = 0;
    if (static_cast<int>(scratch.size()) < boundary.parent.size) scratch.resize(boundary.parent.size);
    for (int i = 0; i < boundary.parent.size; ++i) {
      const int row = rows[i];
      const bool in_marked = ((marked[row >> 6] >> (row & 63)) & 1) != 0;
      const bool goes_left = in_marked == marked_left;
      rows[left] = row;
      scratch[right] = row;
      left += goes_left;
      right += !goes_left;
    }
    if (left != boundary.left_size) throw std::logic_error("Inconsistent split-search view.");
    std::copy_n(scratch.begin(), right, rows + left);
  }

  void prepare_candidates(const FeatureOrder& order, const int* sample, Range node, int depth,
                          const std::vector<int>& features) {
    if (node.size > view_limit) return;
    if (!base.contains(node)) {
      base = node;
      base_depth = depth;
      ++generation;
    }
    const int height = depth - base_depth;
    first_level.resize(features.size());
    int earliest = height;
    for (std::size_t j = 0; j < features.size(); ++j) {
      const int feature = features[j];
      auto& view = views[feature];
      if (view.generation != generation) {
        if (view.rows.capacity() < static_cast<std::size_t>(base.size)) view.rows.reserve(base.size);
        order_rows(order, sample, base, feature, view.rows);
        view.refined.clear();
        view.generation = generation;
      }
      if (static_cast<int>(view.refined.size()) < height) view.refined.resize(height, 0);
      int level = height;
      while (level > 0 && view.refined[level - 1] != levels[level - 1].node_id) --level;
      first_level[j] = level;
      earliest = std::min(earliest, level);
    }
    if (earliest == height) return;
    if (marked.empty()) marked.resize((static_cast<std::size_t>(order.n) + 63) / 64);
    // Descendants may already have reordered rows inside a child. Its range
    // still contains exactly the same bootstrap observations.
    for (int level = earliest; level < height; ++level) {
      const auto& split = levels[level];
      const int right_size = split.parent.size - split.left_size;
      const bool mark_left = split.left_size <= right_size;
      const int* first = sample + split.parent.begin + (mark_left ? 0 : split.left_size);
      const int* end = first + std::min(split.left_size, right_size);
      for (auto row = first; row != end; ++row) marked[*row >> 6] |= std::uint64_t{1} << (*row & 63);
      for (std::size_t j = 0; j < features.size(); ++j) {
        if (first_level[j] > level) continue;
        auto& view = views[features[j]];
        refine(view, split, mark_left);
        view.refined[level] = split.node_id;
      }
      for (auto row = first; row != end; ++row) marked[*row >> 6] = 0;
    }
  }

  const int* ordered_rows(const FeatureOrder& order, const int* sample, Range node,
                          int feature, int parent_feature) {
    if (node.size <= view_limit) return views[feature].rows.data() + (node.begin - base.begin);
    if (feature == parent_feature) return sample + node.begin;
    order_rows(order, sample, node, feature, candidate);
    return candidate.data();
  }

  void keep_candidate_order(Range node, int feature, int parent_feature) {
    if (node.size > view_limit && feature != parent_feature) candidate.swap(winner);
  }

  // Split one sample-ID range at the winning rank. Its two contiguous spans
  // retain the feature/row order used by the original floating-point sums.
  void route_split(int* sample, Range node, int depth, int node_id,
                   int feature, int parent_feature, int k) {
    if (node.size <= view_limit) {
      auto& view = views[feature];
      if (feature != parent_feature) {
        std::copy_n(view.rows.data() + (node.begin - base.begin), node.size, sample + node.begin);
      }
      const int level = depth - base_depth;
      if (level == static_cast<int>(levels.size())) levels.emplace_back();
      levels[level] = {node, k, node_id};
      if (level == static_cast<int>(view.refined.size())) view.refined.push_back(node_id);
      else view.refined[level] = node_id;
    } else if (feature != parent_feature) {
      std::copy_n(winner.begin(), node.size, sample + node.begin);
    }
  }
};
}  // namespace lightrf_routing
