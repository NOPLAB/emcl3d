// SPDX-FileCopyrightText: 2026 nop <noplab90@gmail.com>
// SPDX-License-Identifier: LGPL-3.0-only
#include <emcl3d/particle_filter.hpp>
#include <gtest/gtest.h>
#include <vq_map_server/map3d/vq_map.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

namespace {
using vq_map_server::map3d::VqMap;

float bruteForce(const std::vector<Eigen::Vector3f> &occupied, const Eigen::Vector4f &query,
                 float limit) {
  float best = limit;
  for (const auto &point : occupied) {
    auto delta = (point - query.head<3>()).eval();
    best = std::min(best, (delta.x() * delta.x() + delta.y() * delta.y()) + delta.z() * delta.z());
  }
  return best < limit ? best : std::numeric_limits<float>::infinity();
}

void compareAgainstVoxelCenters(const std::string &backend, uint32_t side) {
  const std::array<uint32_t, 3> dims{side + 3, side + 2, side + 1};
  const std::array<float, 3> origin{-9.25f, 6.125f, -1.75f};
  constexpr float voxel = 0.2f;
  const auto pattern_bytes = (side * side * side + 7) / 8;
  std::vector<uint8_t> dictionary(3 * pattern_bytes);
  std::mt19937 rng(90231 + side);
  for (uint32_t pattern : {1u, 2u}) {
    for (uint32_t bit = 0; bit < side * side * side; ++bit) {
      if (rng() % 67 == 0) dictionary[pattern * pattern_bytes + bit / 8] |= 1 << (bit % 8);
    }
    dictionary[pattern * pattern_bytes] |= 1;
  }
  VqMap snapshot({ "map", voxel, origin, dims, side }, std::move(dictionary),
      {1, 0, 2, 1, 0, 1, 0, 2});
  std::vector<Eigen::Vector3f> occupied;
  for (int z = 0; z < int(dims[2]); ++z)
    for (int y = 0; y < int(dims[1]); ++y)
      for (int x = 0; x < int(dims[0]); ++x)
        if (snapshot.at({x, y, z}) == vq_map_server::map3d::CellState::Occupied)
          occupied.emplace_back(float(origin[0] + (x + .5) * voxel),
                                float(origin[1] + (y + .5) * voxel),
                                float(origin[2] + (z + .5) * voxel));
  ASSERT_FALSE(occupied.empty());
  Eigen::Vector3f low = occupied.front(), high = low;
  for (const auto &point : occupied) {
    low = low.cwiseMin(point);
    high = high.cwiseMax(point);
  }

  emcl3d::Map map(backend);
  map.loadVq(std::move(snapshot));
  EXPECT_EQ(map.bounds().first, low.cast<double>());
  EXPECT_EQ(map.bounds().second, high.cast<double>());
  std::vector<Eigen::Vector4f> queries;
  for (int i = 0; i < 192; ++i) {
    Eigen::Vector4f q = Eigen::Vector4f::Zero();
    for (int axis = 0; axis < 3; ++axis)
      q[axis] = origin[axis] + (double(rng() % 1000) / 1000 * (dims[axis] + 8) - 4) * voxel;
    queries.push_back(q);
  }
  for (float limit : {0.01f, 0.5f, 7.5f, std::numeric_limits<float>::max()}) {
    std::vector<float> distances;
    map.squaredDistances(queries, limit, distances, 2);
    ASSERT_EQ(distances.size(), queries.size());
    for (size_t i = 0; i < queries.size(); ++i) {
      SCOPED_TRACE(i);
      const auto expected = bruteForce(occupied, queries[i], limit);
      if (std::isinf(expected)) EXPECT_TRUE(std::isinf(distances[i]));
      else EXPECT_NEAR(distances[i], expected, 2e-5 * (1 + expected));
    }
  }
}

TEST(VqDistance, MatchesBruteForceAtWordBoundariesAndPartialBlocks) {
  for (uint32_t side : {13u, 32u, 61u, 64u}) {
    SCOPED_TRACE(side);
    compareAgainstVoxelCenters("cpu", side);
  }
}

#ifdef EMCL3D_ENABLE_VULKAN
TEST(VqDistance, VulkanMatchesBruteForceAtWordBoundariesAndPartialBlocks) {
  for (uint32_t side : {13u, 32u, 61u, 64u}) {
    SCOPED_TRACE(side);
    compareAgainstVoxelCenters("vulkan", side);
  }
}
#endif

TEST(VqDistance, UsesExclusiveCutoffAndRejectsPaddingOnlyMap) {
  emcl3d::Map map;
  map.loadVq(VqMap({"map", 2.0, {0, 0, 0}, {1, 1, 1}, 2}, {1}, {0}));
  EXPECT_EQ(map.distance({1, 1, 1}), 0);
  EXPECT_TRUE(std::isinf(map.distance({2, 1, 1}, 1.0f)));
  EXPECT_EQ(map.distance({2, 1, 1}, std::nextafter(1.0f, 2.0f)), 1);
  EXPECT_THROW(map.loadVq(VqMap({"map", 2.0, {0, 0, 0}, {1, 1, 1}, 2}, {0x80}, {0})),
      std::invalid_argument);
  EXPECT_EQ(map.distance({1, 1, 1}), 0);
}
}  // namespace
