#ifndef GUFO_MODELS_MUSE_GLIMMER_VISION_GEOMETRY_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_VISION_GEOMETRY_HPP_

#include <array>
#include <cstdint>
#include <vector>

#include "vision/weights.hpp"

namespace gufo::models::muse_glimmer::vision {

/// Where an image's patches are, for both the GPU and the CPU reference.
struct Geometry {
  /// Throws std::invalid_argument unless both sides are whole tokens.
  Geometry(const VisionConfig& config, std::uint32_t width,
           std::uint32_t height);

  std::uint32_t width{0}, height{0};  ///< In patches.
  [[nodiscard]] std::uint32_t patches() const { return width * height; }

  /// The encoder's order of the patches, window after window: raster indices.
  std::vector<std::uint32_t> order;
  /// Where each window starts in that order, and the end of the last.
  std::vector<std::uint32_t> windows;

  struct Tap {
    std::uint32_t row;  ///< Of the position table.
    float weight;
  };
  /// The table rows a raster patch adds. Outside the table the weight is zero.
  std::vector<std::array<Tap, 4>> taps;
};

}  // namespace gufo::models::muse_glimmer::vision

#endif  // GUFO_MODELS_MUSE_GLIMMER_VISION_GEOMETRY_HPP_
