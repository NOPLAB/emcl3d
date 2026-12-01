// SPDX-License-Identifier: LGPL-3.0-only
#pragma once
#include <Eigen/Core>
#include <memory>
#include <string>
#include <vector>

namespace emcl3d {
struct VulkanTimings;
}
namespace emcl3d::detail {
class MapIndex;
class VqDistance;
class VulkanDistance {
public:
  explicit VulkanDistance(const MapIndex &index);
  explicit VulkanDistance(const VqDistance &map);
  ~VulkanDistance();
  void squaredDistances(const std::vector<Eigen::Vector4f> &queries, float limit,
                        std::vector<float> &output, VulkanTimings *timings);
  std::string deviceName() const;
private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace emcl3d::detail
