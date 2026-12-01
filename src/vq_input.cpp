// SPDX-FileCopyrightText: 2026 nop <noplab90@gmail.com>
// SPDX-License-Identifier: LGPL-3.0-only
#include "vq_input.hpp"

#include <emcl3d/particle_filter.hpp>
#include <rclcpp/rclcpp.hpp>
#include <vq_map_server/map3d/vq_map.hpp>
#include <vq_map_server/msg/vq_map3_d.hpp>

#include <chrono>
#include <future>
#include <memory>
#include <stdexcept>
#include <utility>

namespace emcl3d {
void load_vq_input(rclcpp::Node &owner, const std::string &topic,
    const std::string &map_frame, Map &map) {
  using Snapshot = vq_map_server::msg::VqMap3D;
  const auto context = owner.get_node_base_interface()->get_context();
  auto loader = std::make_shared<rclcpp::Node>(
      std::string(owner.get_name()) + "_map_loader", owner.get_namespace(),
      rclcpp::NodeOptions().context(context).use_global_arguments(false));
  std::promise<Snapshot::ConstSharedPtr> promise;
  auto future = promise.get_future();
  bool delivered = false;
  const auto subscription = loader->create_subscription<Snapshot>(
      topic, rclcpp::QoS(1).reliable().transient_local(),
      [&promise, &delivered](Snapshot::ConstSharedPtr msg) {
        if (!delivered) {
          delivered = true;
          promise.set_value(std::move(msg));
        }
      });
  auto options = rclcpp::ExecutorOptions();
  options.context = context;
  rclcpp::executors::SingleThreadedExecutor executor(options);
  executor.add_node(loader);
  if (executor.spin_until_future_complete(future, std::chrono::seconds(30)) !=
      rclcpp::FutureReturnCode::SUCCESS)
    throw std::runtime_error("No VqMap3D received on " + topic);
  const auto message = future.get();
  if (message->format_version != 1 || message->header.frame_id != map_frame)
    throw std::invalid_argument("VqMap3D must be version 1 and already in map_frame");

  auto snapshot = vq_map_server::map3d::VqMap(
      {message->header.frame_id, message->voxel_size, message->origin,
       message->dimensions, message->block_size},
      message->dictionary, message->indices);
  if (snapshot.blockDimensions() != message->block_dimensions ||
      snapshot.dictionarySize() != message->dictionary_size)
    throw std::invalid_argument("VqMap3D block metadata does not match the payload");
  const auto bytes = snapshot.memoryBytes();
  map.loadVq(std::move(snapshot));
  RCLCPP_INFO(owner.get_logger(), "Loaded VqMap3D for direct queries: %zu compressed map bytes", bytes);
}
}  // namespace emcl3d
