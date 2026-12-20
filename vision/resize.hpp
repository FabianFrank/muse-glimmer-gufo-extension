#ifndef GUFO_MODELS_MUSE_GLIMMER_VISION_RESIZE_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_VISION_RESIZE_HPP_

#include <cstdint>
#include <gufo/ext/image.hpp>

namespace gufo::models::muse_glimmer::vision {

/// Image tokens across and down.
struct TokenGrid {
  std::uint32_t width{0};
  std::uint32_t height{0};
  bool operator==(const TokenGrid&) const = default;
};

/// The grid of at most `max_tokens` whose shape is closest to the image's,
/// among those that round each side of the image's size in tokens of
/// `token_pixels` pixels up or down. Of two equally close ones, which many
/// sizes have and not only squares, the larger: the released processor takes
/// the one a Python set yields first. Throws std::invalid_argument for an empty
/// image.
[[nodiscard]] TokenGrid GridFor(std::uint32_t width, std::uint32_t height,
                                std::uint32_t token_pixels,
                                std::uint32_t max_tokens);

/// Antialiased Lanczos-3 resize of RGB8, without regard to the aspect ratio.
/// Bit-exact with Pillow's.
[[nodiscard]] core::Image ResizeLanczos(const core::Image& image,
                                        std::uint32_t width,
                                        std::uint32_t height);

}  // namespace gufo::models::muse_glimmer::vision

#endif  // GUFO_MODELS_MUSE_GLIMMER_VISION_RESIZE_HPP_
