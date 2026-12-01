// SPDX-FileCopyrightText: 2026 nop <noplab90@gmail.com>
// SPDX-License-Identifier: LGPL-3.0-only
#pragma once

#include <Eigen/Core>
#include <vq_map_server/map3d/vq_map.hpp>
#include <array>
#include <cstdint>
#include <vector>

namespace emcl3d::detail {
class VqDistance {
public:
  explicit VqDistance(vq_map_server::map3d::VqMap map);
  float squaredDistance(const Eigen::Array4f &query, float limit) const;
  const std::vector<uint32_t> &blockIndices() const { return map_.indices(); }
  std::vector<uint32_t> deviceGeometry() const;
  Eigen::Vector3d minimum, maximum;

private:
  struct Box {
    std::array<uint8_t, 3> low{64, 64, 64}, high{};
    bool empty() const { return low[0] == 64; }
    void include(int x, int y, int z);
  };
  Box patternBounds(uint32_t id, const std::array<int, 3> &extent) const;
  uint64_t row(const uint8_t *pattern, unsigned y, unsigned z) const;
  float center(int axis, int cell) const;

  vq_map_server::map3d::VqMap map_;
  std::vector<Box> patterns_;
  int side_;
};
}  // namespace emcl3d::detail
