#ifndef GUFO_MODELS_MUSE_GLIMMER_VISION_REFERENCE_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_VISION_REFERENCE_HPP_

#include <gufo/ext/image.hpp>
#include <vector>

#include "vision/weights.hpp"

namespace gufo::models::muse_glimmer::vision {

/// Encodes an RGB8 image, whose sides are whole tokens, in FP32 on the CPU:
/// [tokens][output size], the text model's rows for it. `residuals` may
/// receive the patches' rows, [patches][hidden] in raster order, before the
/// first layer and after each.
[[nodiscard]] std::vector<float> ReferenceEncode(
    const VisionWeights& model, const core::Image& image,
    std::vector<std::vector<float>>* residuals = nullptr);

}  // namespace gufo::models::muse_glimmer::vision

#endif  // GUFO_MODELS_MUSE_GLIMMER_VISION_REFERENCE_HPP_
