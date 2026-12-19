#include "vision/geometry.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace gufo::models::muse_glimmer::vision {

Geometry::Geometry(const VisionConfig& c, std::uint32_t pixels_across,
                   std::uint32_t pixels_down)
    : width(pixels_across / c.patch_size), height(pixels_down / c.patch_size) {
  const std::uint32_t token = c.patch_size * c.merge_size;
  if (pixels_across == 0 || pixels_down == 0 || pixels_across % token != 0 ||
      pixels_down % token != 0)
    throw std::invalid_argument("the image is not made of whole tokens");
  const std::uint32_t side = c.grid_side;
  for (std::uint32_t top = 0; top < height; top += side) {
    for (std::uint32_t left = 0; left < width; left += side) {
      windows.push_back(static_cast<std::uint32_t>(order.size()));
      for (std::uint32_t y = top; y < std::min(top + side, height); ++y) {
        for (std::uint32_t x = left; x < std::min(left + side, width); ++x)
          order.push_back(y * width + x);
      }
    }
  }
  windows.push_back(patches());

  // The model was trained with the table's axes swapped: raster patch n is
  // looked up as if the image were height patches wide.
  const auto position = [side](std::uint32_t index, std::uint32_t count) {
    return (static_cast<float>(index) + 0.5F) *
               (static_cast<float>(side) / static_cast<float>(count)) -
           0.5F;
  };
  taps.resize(patches());
  for (std::uint32_t n = 0; n < patches(); ++n) {
    const float row = position(n / height, width);
    const float column = position(n % height, height);
    const float row0 = std::floor(row);
    const float column0 = std::floor(column);
    for (std::size_t i = 0; i < 4; ++i) {
      const float r = row0 + static_cast<float>(i / 2);
      const float s = column0 + static_cast<float>(i % 2);
      const float last = static_cast<float>(side) - 1.0F;
      if (r < 0.0F || r > last || s < 0.0F || s > last) {
        taps[n][i] = {0, 0.0F};
        continue;
      }
      taps[n][i] = {
          static_cast<std::uint32_t>(r) * side + static_cast<std::uint32_t>(s),
          (1.0F - std::fabs(row - r)) * (1.0F - std::fabs(column - s))};
    }
  }
}

}  // namespace gufo::models::muse_glimmer::vision
