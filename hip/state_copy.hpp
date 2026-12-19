#ifndef GUFO_MODELS_MUSE_GLIMMER_HIP_STATE_COPY_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_HIP_STATE_COPY_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "hip/layers.hpp"

namespace gufo::models::muse_glimmer::rocm {

inline constexpr std::uint32_t kMaxStateLayers = 64;

/// The keys and values of some layers as rows, one per position:
///   [layer][key, value][kv_head][128] binary16
struct StateRows {
  KvView layers[kMaxStateLayers];
  std::uint32_t count;
  std::uint32_t kv_heads;

  [[nodiscard]] std::size_t RowBytes() const {
    return std::size_t{count} * 2 * kv_heads * kHeadDim * sizeof(std::uint16_t);
  }
};
/// Copies positions [first, first + rows) to `out` or from `in`, which must be
/// device-accessible and 4-byte aligned.
void CopyStateOut(const StateRows& state, std::uint32_t first,
                  std::uint32_t rows, void* out, hipStream_t stream);
void CopyStateIn(const StateRows& state, std::uint32_t first,
                 std::uint32_t rows, const void* in, hipStream_t stream);

}  // namespace gufo::models::muse_glimmer::rocm

#endif  // GUFO_MODELS_MUSE_GLIMMER_HIP_STATE_COPY_HPP_
