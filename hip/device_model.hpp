#ifndef GUFO_MODELS_MUSE_GLIMMER_HIP_DEVICE_MODEL_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_HIP_DEVICE_MODEL_HPP_

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "hip/ggml_gemv.hpp"
#include "hip/layers.hpp"
#include "hip/packed_gemv.hpp"
#include "weights.hpp"

namespace gufo::models::muse_glimmer::rocm {

struct DeviceLayer {
  DeviceMatrix q, k, v, attn_gate, o;
  DeviceMatrix ffn_gate, ffn_up, ffn_down;
  /// The same matrices of a GGUF file (Config::qat_rounding false); then the
  /// ones above are empty.
  DeviceGgml gq, gk, gv, gattn_gate, go, gffn_gate, gffn_up, gffn_down;
  /// Gains of the normalization of the query and the key per head; GGUF only.
  const float* q_norm{nullptr};
  const float* k_norm{nullptr};
  const float* attn_norm{nullptr};
  const float* post_attn_norm{nullptr};
  const float* ffn_norm{nullptr};
  const float* post_ffn_norm{nullptr};
  /// Rotary turns per position of each pair; null on global layers.
  const double* turns{nullptr};
};

/// The language model in device memory, with the files' values.
class DeviceModel {
public:
  ~DeviceModel();
  DeviceModel(const DeviceModel&) = delete;
  DeviceModel& operator=(const DeviceModel&) = delete;

  /// Null with `*error` set when the shape is one the kernels do not take or
  /// device memory runs out. `weights` is not needed afterwards.
  [[nodiscard]] static std::unique_ptr<DeviceModel> Upload(
      const ModelWeights& weights, std::string* error);

  Config config;
  DeviceTable embedding;
  DeviceMatrix lm_head;
  DeviceGgml gembedding, glm_head;  ///< GGUF files
  const float* output_norm{nullptr};
  std::vector<DeviceLayer> layers;
  std::size_t bytes{0};

private:
  DeviceModel() = default;
  void* allocation_{nullptr};
};

}  // namespace gufo::models::muse_glimmer::rocm

#endif  // GUFO_MODELS_MUSE_GLIMMER_HIP_DEVICE_MODEL_HPP_
