#ifndef GUFO_MODELS_MUSE_GLIMMER_WEIGHTS_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_WEIGHTS_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <gufo/ext/platform/mapped_file.hpp>
#include <memory>
#include <string>
#include <vector>

#include "config.hpp"

namespace gufo::models::muse_glimmer {

/// Non-owning view of one packed INT4 matrix in a mapped shard. `cols` is the
/// reduction dimension. Column 2i is the low nibble of byte i of its row, and
/// a weight is (code + offset) * scale with the fp16 scale and fractional
/// offset of its group of 256 columns. The fp16 data is only byte-aligned.
struct PackedMatrix {
  std::uint32_t rows{0};
  std::uint32_t cols{0};
  const std::uint8_t* codes{nullptr};   ///< [rows][cols / 2]
  const std::uint8_t* scale{nullptr};   ///< fp16 [rows][cols / 256]
  const std::uint8_t* offset{nullptr};  ///< fp16 [rows][cols / 256]

  [[nodiscard]] std::size_t SizeBytes() const noexcept {
    return std::size_t{rows} * (cols / 2 + 4 * (cols / kGroupSize));
  }
};

/// Rows of `q` and `k` are in the half-split rotary order: component i of a
/// head pairs with i + head_dim / 2.
struct LayerWeights {
  PackedMatrix q, k, v, attn_gate, o;
  PackedMatrix ffn_gate, ffn_up, ffn_down;
  /// Norm gains with the stored weight's implicit 1 added.
  std::vector<float> attn_norm, post_attn_norm, ffn_norm, post_ffn_norm;
};

/// The language model of a Muse Glimmer INT4 directory. Matrices stay mapped;
/// the vision tensors are left for the encoder.
class ModelWeights {
public:
  /// Null with `*error` set when a file is missing or malformed, or a tensor
  /// is absent or has the wrong type or shape.
  [[nodiscard]] static std::unique_ptr<ModelWeights> Open(
      const std::filesystem::path& directory, std::string* error);

  Config config;
  PackedMatrix embedding;  ///< [vocab][hidden]
  PackedMatrix lm_head;    ///< [vocab][hidden]
  std::vector<float> output_norm;
  std::vector<LayerWeights> layers;

private:
  ModelWeights() = default;
  std::vector<platform::ReadOnlyMappedFile> shards_;
};

}  // namespace gufo::models::muse_glimmer

#endif  // GUFO_MODELS_MUSE_GLIMMER_WEIGHTS_HPP_
