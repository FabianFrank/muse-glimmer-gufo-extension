#ifndef GUFO_MODELS_MUSE_GLIMMER_REFERENCE_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_REFERENCE_HPP_

#include <cstdint>
#include <span>
#include <vector>

#include "draft_weights.hpp"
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
/// Decodes row `row` of a GGUF `matrix` to FP32.
void DecodeRow(const GgmlMatrix& matrix, std::uint32_t row, float* out);
/// Rounds one token's activations to symmetric INT8 with an fp16 scale.
void QuantizeActivations(std::span<float> row);
/// Rounds groups of 32 values to asymmetric INT4.
void QuantizeKv(std::span<float> row);

/// Evaluates `tokens` from position zero in FP32 on the CPU, with no cache,
/// and returns every row's logits, [tokens][vocab]. Both options set follow
/// qat_quantization_spec.json; neither set is plain float arithmetic over
/// the quantized weights. A GGUF model's weights were not trained with the
/// rounding, so it ignores both.
[[nodiscard]] std::vector<float> ReferenceLogits(
    const ModelWeights& model, std::span<const std::int32_t> tokens,
    const ReferenceOptions& options);

/// The drafter in FP32 on the CPU, over the context of one token sequence.
class DraftReference {
public:
  /// `features` are the outputs of the drafter's target layers,
  /// [tokens][target layers][hidden]. With `int8_activations` every quantized
  /// matrix sees its input on the per-token INT8 grid, one grid per target
  /// layer for the fused features; the drafter was trained without.
  DraftReference(const ModelWeights& target, const DraftWeights& draft,
                 std::span<const float> features, bool int8_activations);

  struct Block {
    /// Candidates of the positions after the anchor, best logit first,
    /// [block_size - 1][top_k].
    std::vector<std::int32_t> candidates;
    /// Score of each candidate after each candidate of the position before,
    /// [block_size - 1][top_k][top_k]. The first position's rows are all
    /// those after the anchor.
    std::vector<float> scores;
  };
  /// Drafts after `anchor`, the token at `position`, from the context before
  /// it. The block's rows share the window of its first row.
  [[nodiscard]] Block Draft(std::size_t position, std::int32_t anchor) const;

private:
  struct Kv {
    std::vector<float> k, v;  ///< [tokens][kv dim]
  };
  const ModelWeights& target_;
  const DraftWeights& draft_;
  bool int8_;
  std::vector<Kv> context_;
};

}  // namespace gufo::models::muse_glimmer

#endif  // GUFO_MODELS_MUSE_GLIMMER_REFERENCE_HPP_
