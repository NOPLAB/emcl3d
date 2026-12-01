// SPDX-FileCopyrightText: 2026 nop <noplab90@gmail.com>
// SPDX-License-Identifier: LGPL-3.0-only
#pragma once

#include <string>

namespace rclcpp {class Node;}

namespace emcl3d {
class Map;
void load_vq_input(rclcpp::Node &owner, const std::string &topic,
    const std::string &map_frame, Map &map);
}  // namespace emcl3d
