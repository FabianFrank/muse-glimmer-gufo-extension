#ifndef GUFO_MODELS_MUSE_GLIMMER_HIP_DRAFT_MODEL_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_HIP_DRAFT_MODEL_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "draft_weights.hpp"
#include "hip/ggml_gemv.hpp"
#include "hip/packed_gemv.hpp"

namespace gufo::models::muse_glimmer::rocm {

/// DraftConv in device memory.
struct DeviceConv {
  const std::uint16_t* base{nullptr};
  const std::uint16_t* projection{nullptr};  ///< For MultiplyBrain.
};

struct DraftLayer {
  DeviceMatrix q, k, v, o, ffn_gate, ffn_up, ffn_down;
  DeviceGgml gq, gk, gv, go, gffn_gate, gffn_up, gffn_down;
  DeviceConv attn_conv, ffn_conv;
  const float* attn_norm{nullptr};
  const float* ffn_norm{nullptr};
  const float* q_norm{nullptr};
  const float* k_norm{nullptr};
};

/// The drafter in device memory. Its quantized matrices see INT8 activations
/// like the target's, though it was trained with bfloat16 ones: that changes
/// about a tenth of the proposals and not how many are accepted.
class DraftModel {
public:
  ~DraftModel();
  DraftModel(const DraftModel&) = delete;
  DraftModel& operator=(const DraftModel&) = delete;

  /// Null with `*error` set when the shape is one the kernels do not take or
  /// device memory runs out. `weights` is not needed afterwards.
  [[nodiscard]] static std::unique_ptr<DraftModel> Upload(
      const DraftWeights& weights, std::string* error);

  DraftConfig config;
  /// The fusing matrix, split by target layer so that each layer's features
  /// get their own activation scale.
  std::vector<DeviceMatrix> fuse;
  std::vector<DeviceGgml> gfuse;  ///< GGUF drafters
  const float* context_norm{nullptr};
  const float* output_norm{nullptr};
  std::vector<DraftLayer> layers;
  const double* turns{nullptr};  ///< Rotary turns per position of each pair.
  const std::uint16_t* selector{nullptr};  ///< For MultiplyBrain.
  const std::uint16_t* predecessor{nullptr};
  const std::uint16_t* successor{nullptr};
  std::size_t bytes{0};

private:
  DraftModel() = default;
  void* allocation_{nullptr};
};

}  // namespace gufo::models::muse_glimmer::rocm

#endif  // GUFO_MODELS_MUSE_GLIMMER_HIP_DRAFT_MODEL_HPP_
