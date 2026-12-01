// SPDX-FileCopyrightText: 2026 nop <noplab90@gmail.com>
// SPDX-License-Identifier: LGPL-3.0-only
#include "../src/vq_input.hpp"

#include <emcl3d/particle_filter.hpp>
#include <gtest/gtest.h>
#include <rclcpp/rclcpp.hpp>
#include <vq_map_server/msg/vq_map3_d.hpp>

#include <cmath>

namespace {
using Snapshot = vq_map_server::msg::VqMap3D;

class VqInput : public ::testing::Test {
protected:
  static void SetUpTestSuite() { rclcpp::init(0, nullptr); }
  static void TearDownTestSuite() { rclcpp::shutdown(); }
};

TEST_F(VqInput, RetainedSnapshotSupportsDirectDistancesAtOccupiedCenters) {
  auto publisher = std::make_shared<rclcpp::Node>("map_fixture", "/vq_test");
  auto output = publisher->create_publisher<Snapshot>(
      "static_voxels", rclcpp::QoS(1).reliable().transient_local());
  Snapshot message;
  message.header.frame_id = "map";
  message.format_version = 1;
  message.voxel_size = 2.0;
  message.origin = {-4.0, 6.0, 8.0};
  message.dimensions = {3, 2, 2};
  message.block_dimensions = {2, 1, 1};
  message.block_size = 2;
  message.dictionary_size = 1;
  message.dictionary = {0x81};
  message.indices = {0, 0};
  output->publish(message);

  rclcpp::Node localizer("localizer", "/vq_test");
  emcl3d::Map map;
  emcl3d::load_vq_input(localizer, "static_voxels", "map", map);

  EXPECT_DOUBLE_EQ(map.distance({-3, 7, 9}), 0);
  EXPECT_DOUBLE_EQ(map.distance({-1, 9, 11}), 0);
  EXPECT_DOUBLE_EQ(map.distance({1, 7, 9}), 0);
  EXPECT_NEAR(map.distance({3, 9, 11}), std::sqrt(12.0), 1e-6);
  EXPECT_THROW(emcl3d::load_vq_input(localizer, "static_voxels", "other", map),
      std::invalid_argument);
}
}  // namespace
