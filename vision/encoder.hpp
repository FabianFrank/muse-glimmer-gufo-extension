#ifndef GUFO_MODELS_MUSE_GLIMMER_VISION_ENCODER_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_VISION_ENCODER_HPP_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <gufo/ext/image.hpp>
#include <memory>
#include <span>

#include "vision/weights.hpp"

namespace gufo::models::muse_glimmer::vision {

/// The image encoder on the GPU: binary16 weights, activations and attention,
/// FP32 sums and residual rows. Calls must be serialized, but it shares
/// nothing with the language model.
class Encoder {
public:
  /// Device rows of FP32, [rows][width]: the language model's normalized
  /// embeddings of an image's tokens.
  class Embedding {
  public:
    ~Embedding();
    Embedding(const Embedding&) = delete;
    Embedding& operator=(const Embedding&) = delete;
    [[nodiscard]] const float* data() const noexcept { return data_; }
    [[nodiscard]] std::uint32_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::uint32_t width() const noexcept { return width_; }

  private:
    friend class Encoder;
    Embedding(std::uint32_t rows, std::uint32_t width);
    float* data_{nullptr};
    std::uint32_t rows_;
    std::uint32_t width_;
  };

  /// Keeps `weights` mapped; the first Encode uploads them. Throws
  /// std::invalid_argument for a shape the kernels do not support.
  explicit Encoder(std::unique_ptr<VisionWeights> weights);
  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;

  struct Control {
    /// Runs after every layer but the last, with no device work pending.
    /// False abandons the image.
    std::function<bool()> between;
    /// Receives the patches' rows, [patches][hidden] in raster order, before
    /// the first layer and after each.
    std::function<void(std::span<const float>)> residuals;
  };
  /// Encodes an RGB8 image whose sides are whole tokens. Null when abandoned.
  /// Throws std::runtime_error when device memory runs out.
  [[nodiscard]] std::unique_ptr<Embedding> Encode(const core::Image& image,
                                                  const Control& control);

  [[nodiscard]] const VisionConfig& config() const { return weights_->config; }
  /// Device memory the weights and the largest image take.
  [[nodiscard]] std::size_t MaxBytes() const noexcept;
  /// Device memory held now: none before the first Encode.
  [[nodiscard]] std::size_t ResidentBytes() const noexcept;

private:
  struct Device;
  std::unique_ptr<VisionWeights> weights_;
  std::unique_ptr<Device> device_;
  std::atomic<std::size_t> resident_{0};
};

}  // namespace gufo::models::muse_glimmer::vision

#endif  // GUFO_MODELS_MUSE_GLIMMER_VISION_ENCODER_HPP_
