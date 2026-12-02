// SPDX-FileCopyrightText: 2026 nop <noplab90@gmail.com>
// SPDX-License-Identifier: LGPL-3.0-only
#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <memory>
#include <limits>
#include <random>
#include <string>
#include <vector>
#include <utility>

namespace vq_map_server::map3d { class VqMap; }

namespace emcl3d {
using Pose = Eigen::Isometry3d;
using Matrix6 = Eigen::Matrix<double, 6, 6>;
struct Particle {
  Pose pose = Pose::Identity();
  double weight = 0;
};
struct Config {
  int num_particles = 500;
  int num_threads = 0;  // <= 0 uses all available CPU cores.
  unsigned random_seed = 1;
  double resample_ess_ratio = 0.5;
  double sigma_hit = 0.3, z_hit = 0.95, z_random = 0.05;
  double likelihood_temperature = 10;
  double inlier_distance = 0.5, min_inlier_ratio = 0.3, alpha_threshold = 0.5;
  int reset_confirmation_updates = 3, min_valid_points = 20;
  Eigen::Vector3d translation_noise = Eigen::Vector3d::Constant(0.1);
  Eigen::Vector3d rotation_noise = Eigen::Vector3d::Constant(0.1);
  // Lower bound of the motion-noise scale, so a stationary robot keeps diffusing.
  double min_noise_scale = 0;
  Eigen::Vector3d expansion_translation = Eigen::Vector3d::Constant(0.2);
  Eigen::Vector3d expansion_rotation = Eigen::Vector3d::Constant(0.1);
};
struct VulkanTimings {
  double upload_ms = 0, submit_wait_ms = 0, readback_ms = 0;
};
struct FilterTimings {
  double query_preparation_ms = 0, likelihood_ms = 0;
  VulkanTimings vulkan;
};
class Map {
public:
  explicit Map(const std::string &compute_backend = "cpu");
  ~Map();
  // Load before sharing; concurrent distance/contains queries are read-only.
  // Do not call load concurrently with queries.
  void load(const std::string &path, double voxel_size);
  void loadVq(vq_map_server::map3d::VqMap map);
  // Search below the squared limit; omitted points return infinity.
  double distance(const Eigen::Vector3d &point,
      float squared_limit = std::numeric_limits<float>::max()) const;
  // Batched XYZ queries use the selected backend; their fourth lane is ignored.
  // Scalar diagnostics stay on CPU.
  void squaredDistances(const std::vector<Eigen::Vector4f> &queries, float squared_limit,
      std::vector<float> &output, int num_threads = 1) const;
  void squaredDistances(const std::vector<Eigen::Vector4f> &queries, float squared_limit,
      std::vector<float> &output, int num_threads, VulkanTimings *timings) const;
  bool usesGpu() const;
  std::string deviceName() const;
  bool contains(const Eigen::Vector3d &point, double margin) const;
  std::pair<Eigen::Vector3d, Eigen::Vector3d> bounds() const;
private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
struct Estimate {
  Pose pose = Pose::Identity();
  Matrix6 covariance = Matrix6::Zero();
  double alpha = 0, ess = 0;
  bool reset = false;
};
class ParticleFilter {
public:
  ParticleFilter(Config config, std::shared_ptr<const Map> map);
  void initialize(const Pose &pose, const Matrix6 &covariance);
  Estimate update(const Pose &odom_delta, const std::vector<Eigen::Vector3d> &points_base);
  Estimate update(const Pose &odom_delta, const std::vector<Eigen::Vector3d> &points_base,
      FilterTimings *timings);
  const std::vector<Particle> &particles() const { return particles_; }
private:
  double evaluate(const std::vector<Eigen::Vector3d> &points, FilterTimings *timings);
  Estimate estimate() const;
  void resample();
  Config config_;
  std::shared_ptr<const Map> map_;
  std::vector<Particle> particles_;
  std::vector<Eigen::Vector4f> queries_;
  std::vector<float> squared_distances_;
  std::vector<size_t> slots_;  // Query block of each scan point in the GPU batch.
  std::mt19937 random_;
  int bad_updates_ = 0;
};
}  // namespace emcl3d
