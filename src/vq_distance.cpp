// SPDX-FileCopyrightText: 2026 nop <noplab90@gmail.com>
// SPDX-License-Identifier: LGPL-3.0-only
#include "vq_distance.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace emcl3d::detail {
namespace {
constexpr float infinity = std::numeric_limits<float>::infinity();
constexpr float slack = 1 + 16 * std::numeric_limits<float>::epsilon();

uint64_t lowBits(unsigned width) {
  return width == 64 ? ~uint64_t{0} : (uint64_t{1} << width) - 1;
}
int firstBit(uint64_t bits) { return __builtin_ctzll(bits); }
int lastBit(uint64_t bits) { return 63 - __builtin_clzll(bits); }
float square(float value) { return value * value; }
float gap(float point, float low, float high) {
  return std::max({low - point, point - high, 0.0f});
}
}  // namespace

void VqDistance::Box::include(int x, int y, int z) {
  const std::array<uint8_t, 3> cell{
      static_cast<uint8_t>(x), static_cast<uint8_t>(y), static_cast<uint8_t>(z)};
  for (int axis = 0; axis < 3; ++axis) {
    low[axis] = std::min(low[axis], cell[axis]);
    high[axis] = std::max(high[axis], cell[axis]);
  }
}

uint64_t VqDistance::row(const uint8_t *pattern, unsigned y, unsigned z) const {
  const unsigned bit = side_ * (y + side_ * z);
  const unsigned byte = bit / 8, shift = bit % 8;
  const unsigned bytes = (side_ + shift + 7) / 8;
  uint64_t value = 0;
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
  std::memcpy(&value, pattern + byte, std::min(bytes, 8u));
#else
  for (unsigned i = 0; i < std::min(bytes, 8u); ++i)
    value |= uint64_t{pattern[byte + i]} << (8 * i);
#endif
  value >>= shift;
  if (bytes == 9) value |= uint64_t{pattern[byte + 8]} << (64 - shift);
  return value & lowBits(side_);
}

VqDistance::Box VqDistance::patternBounds(uint32_t id, const std::array<int, 3> &extent) const {
  const auto *pattern = map_.dictionary().data() + size_t(id) * map_.patternBytes();
  Box bounds;
  for (int z = 0; z < extent[2]; ++z)
    for (int y = 0; y < extent[1]; ++y)
      if (auto bits = row(pattern, y, z) & lowBits(extent[0])) {
        bounds.include(firstBit(bits), y, z);
        bounds.include(lastBit(bits), y, z);
      }
  return bounds;
}

float VqDistance::center(int axis, int cell) const {
  const auto &meta = map_.metadata();
  return static_cast<float>(meta.origin[axis] + (cell + 0.5) * meta.voxel_size);
}

VqDistance::VqDistance(vq_map_server::map3d::VqMap map)
    : minimum(Eigen::Vector3d::Constant(infinity)), maximum(-minimum), map_(std::move(map)),
      side_(static_cast<int>(map_.metadata().block_size)) {
  const std::array<int, 3> full{side_, side_, side_};
  patterns_.reserve(map_.dictionarySize());
  for (size_t i = 0; i < map_.dictionarySize(); ++i)
    patterns_.push_back(patternBounds(static_cast<uint32_t>(i), full));

  const auto &dims = map_.blockDimensions();
  const auto &cells = map_.metadata().dimensions;
  const auto &indices = map_.indices();
  for (size_t i = 0; i < indices.size(); ++i) {
    const auto id = indices[i];
    auto box = patterns_[id];
    if (box.empty()) continue;
    const std::array<int, 3> base{
        int(i % dims[0]) * side_, int(i / dims[0] % dims[1]) * side_,
        int(i / dims[0] / dims[1]) * side_};
    const std::array<int, 3> extent{
        std::min(side_, int(cells[0]) - base[0]), std::min(side_, int(cells[1]) - base[1]),
        std::min(side_, int(cells[2]) - base[2])};
    if (box.high[0] >= extent[0] || box.high[1] >= extent[1] || box.high[2] >= extent[2])
      box = patternBounds(id, extent);
    if (box.empty()) continue;
    for (int axis = 0; axis < 3; ++axis) {
      minimum[axis] = std::min(minimum[axis], double(center(axis, base[axis] + box.low[axis])));
      maximum[axis] = std::max(maximum[axis], double(center(axis, base[axis] + box.high[axis])));
    }
  }
  if (!minimum.allFinite() || !maximum.allFinite())
    throw std::invalid_argument("VQ map has no finite occupied bounds");
}

float VqDistance::squaredDistance(const Eigen::Array4f &query, float limit) const {
  if (!(limit > 0) || !query.head<3>().allFinite()) return infinity;
  const auto &meta = map_.metadata();
  const auto &dims = map_.blockDimensions();
  const auto &indices = map_.indices();
  const auto *dictionary = map_.dictionary().data();
  const auto pattern_bytes = map_.patternBytes();
  std::array<double, 3> local{};
  std::array<int, 3> home{};
  float best = limit;
  for (int axis = 0; axis < 3; ++axis) {
    local[axis] = (double(query[axis]) - meta.origin[axis]) / meta.voxel_size - 0.5;
    home[axis] = static_cast<int>(std::clamp(
        std::floor(local[axis] / side_), 0.0, double(dims[axis] - 1)));
  }

  // Each side offers monotonically increasing distance to the next block.
  // Visit the nearer one first so a hit can prune the rest of the search.
  const auto visit_axis = [&](int axis, float partial, auto visit) {
    const auto block_gap = [&](int block) {
      const int first = block * side_;
      const int last = first + std::min(side_, int(meta.dimensions[axis]) - first) - 1;
      return square(gap(query[axis], center(axis, first), center(axis, last)));
    };
    int left = home[axis], right = left + 1;
    float left_gap = block_gap(left);
    float right_gap = right < int(dims[axis]) ? block_gap(right) : infinity;
    while (left >= 0 || right < int(dims[axis])) {
      const bool on_left = right >= int(dims[axis]) || (left >= 0 && left_gap <= right_gap);
      const float lower = partial + (on_left ? left_gap : right_gap);
      if (lower > best * slack) break;
      if (on_left) {
        visit(left--, lower);
        left_gap = left >= 0 ? block_gap(left) : infinity;
      } else {
        visit(right++, lower);
        right_gap = right < int(dims[axis]) ? block_gap(right) : infinity;
      }
    }
  };

  visit_axis(2, 0, [&](int zb, float z_gap) {
    visit_axis(1, z_gap, [&](int yb, float yz_gap) {
      visit_axis(0, yz_gap, [&](int xb, float) {
        const auto id = indices[xb + size_t(dims[0]) * (yb + size_t(dims[1]) * zb)];
        const auto &box = patterns_[id];
        if (box.empty()) return;
        const std::array<int, 3> base{xb * side_, yb * side_, zb * side_};
        std::array<int, 3> end;
        std::array<float, 3> lower;
        for (int axis = 0; axis < 3; ++axis) {
          end[axis] = std::min<int>(box.high[axis], int(meta.dimensions[axis]) - base[axis] - 1);
          if (end[axis] < box.low[axis]) return;
          lower[axis] = square(gap(query[axis], center(axis, base[axis] + box.low[axis]),
              center(axis, base[axis] + end[axis])));
        }
        if ((lower[0] + lower[1]) + lower[2] > best * slack) return;
        const auto *pattern = dictionary + size_t(id) * pattern_bytes;
        const auto valid_x = lowBits(end[0] + 1);
        const auto left_x = lowBits(static_cast<unsigned>(
            std::clamp(std::floor(local[0]) - base[0] + 1, 0.0, double(end[0] + 1))));
        for (int z = box.low[2]; z <= end[2]; ++z) {
          const float dz = square(center(2, base[2] + z) - query[2]);
          if ((lower[0] + lower[1]) + dz > best * slack) continue;
          for (int y = box.low[1]; y <= end[1]; ++y) {
            const float dy = square(center(1, base[1] + y) - query[1]);
            if ((lower[0] + dy) + dz > best * slack) continue;
            const auto occupied = row(pattern, y, z) & valid_x;
            // The two occupied X positions bracketing the query are enough.
            if (const auto left = occupied & left_x)
              best = std::min(best, (square(center(0, base[0] + lastBit(left)) - query[0]) + dy) + dz);
            if (const auto right = occupied & ~left_x)
              best = std::min(best, (square(center(0, base[0] + firstBit(right)) - query[0]) + dy) + dz);
          }
        }
      });
    });
  });
  return best < limit ? best : infinity;
}

std::vector<uint32_t> VqDistance::deviceGeometry() const {
  const auto &meta = map_.metadata();
  const auto &dims = map_.blockDimensions();
  const auto &dictionary = map_.dictionary();
  constexpr size_t header = 13;
  const size_t dictionary_start = header + 2 * patterns_.size();
  if (dictionary_start > UINT32_MAX || dictionary.size() > UINT32_MAX ||
      map_.indices().size() > UINT32_MAX ||
      std::any_of(meta.dimensions.begin(), meta.dimensions.end(),
          [](uint32_t n) { return n > (1u << 23); }))
    throw std::length_error("Vulkan: VQ map exceeds the compressed shader's index range");

  // Header and bounds use words; the dictionary stays bit-packed. Two zero
  // words allow a straddling row to read the last word without crossing the buffer.
  std::vector<uint32_t> words(dictionary_start + (dictionary.size() + 3) / 4 + 2, 0);
  std::memcpy(words.data(), meta.origin.data(), sizeof(float) * 3);
  std::memcpy(words.data() + 3, &meta.voxel_size, sizeof(float));
  std::copy(meta.dimensions.begin(), meta.dimensions.end(), words.begin() + 4);
  words[7] = meta.block_size;
  std::copy(dims.begin(), dims.end(), words.begin() + 8);
  words[11] = static_cast<uint32_t>(map_.patternBytes());
  words[12] = static_cast<uint32_t>(dictionary_start);
  const auto pack = [](const std::array<uint8_t, 3> &box) {
    return uint32_t{box[0]} | (uint32_t{box[1]} << 8) | (uint32_t{box[2]} << 16);
  };
  for (size_t i = 0; i < patterns_.size(); ++i) {
    words[header + 2 * i] = pack(patterns_[i].low);
    words[header + 2 * i + 1] = pack(patterns_[i].high);
  }
  for (size_t i = 0; i < dictionary.size(); ++i)
    words[dictionary_start + i / 4] |= uint32_t{dictionary[i]} << (8 * (i % 4));
  return words;
}
}  // namespace emcl3d::detail
