#ifndef GUFO_MODELS_MUSE_GLIMMER_HIP_EXECUTOR_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_HIP_EXECUTOR_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "hip/device_model.hpp"
#include "hip/layers.hpp"

namespace gufo::models::muse_glimmer::rocm {

/// One session's keys and values. Global layers keep every position; sliding
/// layers keep a ring that holds the window behind any forward, so moving
/// back by up to the executor's max_rows needs no copy.
struct KvCache {
  KvCache() = default;
  ~KvCache();
  KvCache(const KvCache&) = delete;
  KvCache& operator=(const KvCache&) = delete;

  std::vector<KvView> layers;
  std::uint32_t max_context{0};
  std::size_t bytes{0};
  void* allocation{nullptr};
};

/// Runs the language model on one stream. Scratch is shared by every cache;
/// calls must be serialized.
class Executor {
public:
  /// `max_rows` bounds one Forward, and `max_context` every cache. Throws
  /// std::runtime_error when device memory runs out.
  Executor(const DeviceModel& model, std::uint32_t max_rows,
           std::uint32_t max_logit_rows, std::uint32_t max_context);
  ~Executor();
  Executor(const Executor&) = delete;
  Executor& operator=(const Executor&) = delete;

  /// Null with `*error` set when device memory runs out.
  [[nodiscard]] std::unique_ptr<KvCache> CreateCache(std::uint32_t max_context,
                                                     std::string* error) const;

  /// Evaluates `tokens` at positions first_position onwards and computes the
  /// logits of the last `logit_rows`. `cache` must hold every position before
  /// them. Up to kMaxGemvRows tokens, a row does not depend on the batch.
  void Forward(KvCache& cache, std::span<const std::int32_t> tokens,
               std::uint32_t first_position, std::uint32_t logit_rows);

  /// Receives the residual rows [rows][hidden] after each layer of every
  /// Forward: device memory, valid until the layer after it runs on `stream`.
  using Tap = std::function<void(std::uint32_t layer, const float* rows,
                                 std::uint32_t count, hipStream_t stream)>;
  void SetTap(Tap tap) { tap_ = std::move(tap); }

  /// Waits for the last Forward and copies its logits, [logit_rows][vocab].
  void ReadLogits(std::vector<float>* out);
  /// Waits for the last Forward and returns the best token of each logit row.
  [[nodiscard]] std::vector<std::int32_t> ReadArgmax();

private:
  void Project(const DeviceMatrix& w, const DeviceActivations& x, float* y,
               std::uint32_t rows);
  void Layer(KvCache& cache, std::uint32_t index, std::uint32_t rows,
             std::uint32_t first_position);

  const DeviceModel& model_;
  Tap tap_;
  std::uint32_t max_rows_, max_logit_rows_, max_context_, segment_;
  std::uint32_t last_logit_rows_{0};
  hipStream_t stream_{nullptr};
  void* scratch_{nullptr};
  std::int32_t* tokens_{nullptr};  ///< Host memory the device reads.
  std::int32_t* argmax_{nullptr};  ///< Host memory the device writes.
  float *x_{nullptr}, *hidden_{nullptr};
  float *q_{nullptr}, *k_{nullptr}, *v_{nullptr};
  float *attn_gate_{nullptr}, *attn_{nullptr}, *partials_{nullptr};
  std::uint16_t* q_half_{nullptr};
  float *gate_{nullptr}, *up_{nullptr}, *logits_{nullptr};
  DeviceActivations act_;
};

}  // namespace gufo::models::muse_glimmer::rocm

#endif  // GUFO_MODELS_MUSE_GLIMMER_HIP_EXECUTOR_HPP_
