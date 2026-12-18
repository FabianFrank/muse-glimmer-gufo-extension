#ifndef GUFO_MODELS_MUSE_GLIMMER_REFERENCE_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_REFERENCE_HPP_

#include <cstdint>
#include <span>
#include <vector>

#include "weights.hpp"

namespace gufo::models::muse_glimmer {

struct ReferenceOptions {
  /// Round every linear layer's input to the trained per-token INT8 grid.
  bool int8_activations{true};
  /// Round the global layers' keys and values to the trained INT4 grid.
  bool int4_global_kv{true};
  /// Rounds queries, keys and values to binary16, as the GPU stores them.
  bool half_attention{false};
  /// Receives the residual rows after each layer, [layers][tokens * hidden].
  std::vector<std::vector<float>>* residuals{nullptr};
};

/// Decodes row `row` of `matrix` to FP32.
void DecodeRow(const PackedMatrix& matrix, std::uint32_t row, float* out);
/// Rounds one token's activations to symmetric INT8 with an fp16 scale.
void QuantizeActivations(std::span<float> row);
/// Rounds groups of 32 values to asymmetric INT4.
void QuantizeKv(std::span<float> row);

/// Evaluates `tokens` from position zero in FP32 on the CPU, with no cache,
/// and returns every row's logits, [tokens][vocab]. Both options set follow
/// qat_quantization_spec.json; neither set is plain float arithmetic over
/// the quantized weights.
[[nodiscard]] std::vector<float> ReferenceLogits(
    const ModelWeights& model, std::span<const std::int32_t> tokens,
    const ReferenceOptions& options);

}  // namespace gufo::models::muse_glimmer

#endif  // GUFO_MODELS_MUSE_GLIMMER_REFERENCE_HPP_
