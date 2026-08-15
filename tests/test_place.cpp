#include "harness.hpp"
#include "muster/core.hpp"
#include "muster/gpu.hpp"

using namespace muster;

namespace {

// The mock fabric: even/odd pairs are NVLinked, groups of four share a PCIe
// switch, groups of eight a host bridge, wider crosses sockets.
Topology mock_topo(int n) {
  auto inv = gpu::open_mock(n);
  return inv->topology();
}

std::vector<int> all(int n) {
  std::vector<int> v;
  for (int i = 0; i < n; ++i) v.push_back(i);
  return v;
}

}  // namespace

TEST(place, single_gpu_takes_the_lowest_free_index) {
  const auto topo = mock_topo(8);
  auto got = place({3, 1, 6}, 1, topo);
  REQUIRE(got.size() == 1);
  CHECK_EQ(got[0], 1);
}

TEST(place, two_gpu_job_prefers_an_nvlink_pair) {
  const auto topo = mock_topo(8);
  auto got = place(all(8), 2, topo);
  REQUIRE(got.size() == 2);
  CHECK_EQ(topo.dist[static_cast<std::size_t>(got[0])][static_cast<std::size_t>(got[1])],
           int(kLinkNVLink));
  CHECK_EQ(got[0], 0);
  CHECK_EQ(got[1], 1);
}

TEST(place, falls_back_to_the_next_pair_when_the_first_is_busy) {
  const auto topo = mock_topo(8);
  // 0 and 1 are in use, so the next NVLink pair is 2,3 — not 2,4, which would
  // cross a PCIe switch for no reason.
  auto got = place({2, 3, 4, 5, 6, 7}, 2, topo);
  REQUIRE(got.size() == 2);
  CHECK_EQ(topo.cost(got), int(kLinkNVLink));
  CHECK_EQ(got[0], 2);
  CHECK_EQ(got[1], 3);
}

TEST(place, four_gpu_job_stays_inside_one_pcie_group) {
  const auto topo = mock_topo(16);
  auto got = place(all(16), 4, topo);
  REQUIRE(got.size() == 4);
  // Every chosen device must be in the same group of four.
  for (int g : got) CHECK_EQ(g / 4, got[0] / 4);
  // Two NVLink pairs (cost 1 each) plus four cross-pair PIX hops (cost 2).
  CHECK_EQ(topo.cost(got), 2 * kLinkNVLink + 4 * kLinkPIX);
}

TEST(place, avoids_crossing_sockets_when_a_local_set_exists) {
  const auto topo = mock_topo(16);
  // Free devices span two sockets, but 8..11 sit together.
  auto got = place({0, 8, 9, 10, 11}, 4, topo);
  REQUIRE(got.size() == 4);
  for (int g : got) CHECK(g >= 8);
}

TEST(place, returns_empty_when_the_job_does_not_fit) {
  const auto topo = mock_topo(8);
  CHECK(place({0, 1}, 4, topo).empty());
  CHECK(place({}, 1, topo).empty());
  CHECK(place({0}, 0, topo).empty());
}

TEST(place, is_deterministic_for_identical_requests) {
  const auto topo = mock_topo(8);
  const auto a = place(all(8), 3, topo);
  const auto b = place(all(8), 3, topo);
  CHECK(a == b);
  // Input order must not change the answer either.
  const auto c = place({7, 5, 3, 1, 6, 4, 2, 0}, 3, topo);
  CHECK(a == c);
}

TEST(place, handles_a_wide_node_without_exploding) {
  // 64 devices choose 6 is 74 million combinations, so this must take the
  // greedy path rather than the exhaustive one.
  const auto topo = mock_topo(64);
  auto got = place(all(64), 6, topo);
  REQUIRE(got.size() == 6);
  // Greedy is not optimal, but it must still stay inside one host bridge.
  for (int g : got) CHECK_EQ(g / 8, got[0] / 8);
}

TEST(place, flat_topology_still_returns_a_valid_set) {
  const auto topo = Topology::flat(4);
  auto got = place(all(4), 2, topo);
  REQUIRE(got.size() == 2);
  CHECK_EQ(got[0], 0);
  CHECK_EQ(got[1], 1);
}
