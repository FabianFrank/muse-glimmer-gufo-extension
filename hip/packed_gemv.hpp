#ifndef GUFO_MODELS_MUSE_GLIMMER_HIP_PACKED_GEMV_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_HIP_PACKED_GEMV_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::muse_glimmer::rocm {

/// A packed INT4 matrix in device memory, in the file's layout
/// (PackedMatrix). The codes are 16-byte aligned.
struct DeviceMatrix {
  std::uint32_t rows{0};
  std::uint32_t cols{0};
  const std::uint32_t* codes{nullptr};   ///< [rows][cols / 8]
  const std::uint16_t* scale{nullptr};   ///< fp16 [rows][cols / 256]
  const std::uint16_t* offset{nullptr};  ///< fp16 [rows][cols / 256]
};

/// Activation rows on the trained per-token INT8 grid. The codes of columns
/// 8j .. 8j+7 are two words: the four even columns, then the four odd ones,
/// matching the nibbles of a weight word.
struct DeviceActivations {
  std::uint32_t* codes{nullptr};  ///< [rows][cols / 4]
  float* sums{nullptr};           ///< [rows][cols / 256], sum of each group
  float* scale{nullptr};          ///< [rows]
};

/// Most activation rows LaunchPackedGemv takes.
inline constexpr std::uint32_t kMaxGemvRows = 16;

/// Quantizes x [rows][cols] as QuantizeActivations (reference.hpp) does.
/// `cols` is a multiple of 256.
void QuantizeActivationRows(const float* x, const DeviceActivations& out,
                            std::uint32_t rows, std::uint32_t cols,
                            hipStream_t stream);

/// y [rows][w.rows] = x W^T for 1 to kMaxGemvRows activation rows. Products
/// are exact integers and every row adds in the same order, so a row's result
/// does not depend on the others or on their number. Returns false without
/// launching for unsupported shapes.
[[nodiscard]] bool LaunchPackedGemv(const DeviceMatrix& w,
                                    const DeviceActivations& x, float* y,
                                    std::uint32_t rows, hipStream_t stream);

}  // namespace gufo::models::muse_glimmer::rocm

#endif  // GUFO_MODELS_MUSE_GLIMMER_HIP_PACKED_GEMV_HPP_
