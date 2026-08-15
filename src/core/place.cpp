#include <algorithm>

#include "muster/core.hpp"

namespace muster {
namespace {

// Bounds the brute-force search. Choosing 4 of 16 is 1820 combinations, so
// 20k covers any single node anyone actually owns, in a few hundred
// microseconds.
constexpr int kExhaustiveCap = 20000;

// C(n,k), saturating rather than overflowing so the cap check stays meaningful.
int combinations(int n, int k) {
  if (k > n - k) k = n - k;
  long long result = 1;
  for (int i = 0; i < k; ++i) {
    result = result * (n - i) / (i + 1);
    if (result > kExhaustiveCap) return kExhaustiveCap + 1;
  }
  return static_cast<int>(result);
}

// Walk every k-subset and keep the cheapest by topology cost. Ties break
// toward the lowest device indices, which matters more than it sounds: users
// and tests both expect placement to be stable across identical requests.
std::vector<int> best_combination(const std::vector<int>& cand, int n, const Topology& topo) {
  std::vector<int> best;
  int best_cost = -1;
  std::vector<int> pick;
  pick.reserve(static_cast<std::size_t>(n));

  auto walk = [&](auto&& self, int start) -> void {
    if (static_cast<int>(pick.size()) == n) {
      int c = topo.cost(pick);
      if (best_cost < 0 || c < best_cost) {
        best_cost = c;
        best = pick;
      }
      return;
    }
    // Stop once too few candidates remain to complete the set.
    const int need = n - static_cast<int>(pick.size());
    for (int i = start; i <= static_cast<int>(cand.size()) - need; ++i) {
      pick.push_back(cand[static_cast<std::size_t>(i)]);
      self(self, i + 1);
      pick.pop_back();
    }
  };
  walk(walk, 0);
  return best;
}

// Seed at each candidate and repeatedly add whichever device is closest to the
// set chosen so far, keeping the best seed's result. Not optimal, but never
// worse than ignoring topology.
std::vector<int> greedy_cluster(const std::vector<int>& cand, int n, const Topology& topo) {
  std::vector<int> best;
  int best_cost = -1;

  for (int seed : cand) {
    std::vector<int> set{seed};
    std::vector<bool> used(cand.size(), false);
    for (std::size_t i = 0; i < cand.size(); ++i) {
      if (cand[i] == seed) used[i] = true;
    }
    while (static_cast<int>(set.size()) < n) {
      int best_next = -1, best_delta = -1;
      std::size_t best_idx = 0;
      for (std::size_t i = 0; i < cand.size(); ++i) {
        if (used[i]) continue;
        int delta = 0;
        for (int s : set) {
          delta += topo.dist[static_cast<std::size_t>(s)][static_cast<std::size_t>(cand[i])];
        }
        if (best_next < 0 || delta < best_delta) {
          best_next = cand[i];
          best_delta = delta;
          best_idx = i;
        }
      }
      if (best_next < 0) break;
      set.push_back(best_next);
      used[best_idx] = true;
    }
    if (static_cast<int>(set.size()) < n) continue;
    int c = topo.cost(set);
    if (best_cost < 0 || c < best_cost) {
      best_cost = c;
      std::sort(set.begin(), set.end());
      best = set;
    }
  }
  return best;
}

}  // namespace

std::vector<int> place(const std::vector<int>& free, int n, const Topology& topo) {
  if (n <= 0 || static_cast<int>(free.size()) < n) return {};
  std::vector<int> cand = free;
  std::sort(cand.begin(), cand.end());
  if (n == 1) return {cand.front()};
  if (combinations(static_cast<int>(cand.size()), n) <= kExhaustiveCap) {
    return best_combination(cand, n, topo);
  }
  return greedy_cluster(cand, n, topo);
}

}  // namespace muster
