#ifndef GUFO_MODELS_MUSE_GLIMMER_HIP_DEVICE_MODEL_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_HIP_DEVICE_MODEL_HPP_

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "hip/layers.hpp"
#include "hip/packed_gemv.hpp"
#include "weights.hpp"

namespace gufo::models::muse_glimmer::rocm {

struct DeviceLayer {
  DeviceMatrix q, k, v, attn_gate, o;
  DeviceMatrix ffn_gate, ffn_up, ffn_down;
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
  const float* output_norm{nullptr};
  std::vector<DeviceLayer> layers;
  std::size_t bytes{0};

private:
  DeviceModel() = default;
  void* allocation_{nullptr};
};

}  // namespace gufo::models::muse_glimmer::rocm

#endif  // GUFO_MODELS_MUSE_GLIMMER_HIP_DEVICE_MODEL_HPP_
