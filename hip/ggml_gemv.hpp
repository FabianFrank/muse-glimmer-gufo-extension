#ifndef GUFO_MODELS_MUSE_GLIMMER_HIP_GGML_GEMV_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_HIP_GGML_GEMV_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::muse_glimmer::rocm {

/// The GGML storage types of a GGUF file's matrices that the kernels read.
/// Blocks are as ggml defines them; GgmlRowBytes gives the size of a row.
enum class GgmlKind : std::uint8_t {
  kF32,
  kF16,
  kBF16,
  kQ4_0,
  kQ8_0,
  kIQ4_NL,
  kIQ3_S,
  kQ4_K,
  kQ5_K,
  kQ6_K,
  kIQ4_XS,
};

/// Bytes of a row of `cols` values; `cols` is a multiple of 256.
[[nodiscard]] std::size_t GgmlRowBytes(GgmlKind kind, std::uint32_t cols);

/// A matrix of a GGUF file in device memory, in the file's blocks. Rows are
/// [rows][GgmlRowBytes(kind, cols)] bytes, 16-byte aligned.
struct DeviceGgml {
  std::uint32_t rows{0};
  std::uint32_t cols{0};
  GgmlKind kind{GgmlKind::kF32};
  const std::uint8_t* data{nullptr};
};

/// y = x W^T for `rows` rows of FP32 activations x [rows][w.cols], giving
/// y [rows][w.rows]. A row of y depends on its row of x alone: products are
/// added in an order that does not depend on `rows`, so the rows of one call
/// equal those of calls with other widths to the last bit. Up to
/// kMaxGemvRows rows take one pass over the weights; more take one per
/// kMaxGemvRows rows.
void ProjectGgml(const DeviceGgml& w, const float* x, float* y,
                 std::uint32_t rows, hipStream_t stream);

/// x[r] = rms(row tokens[r] of `table`) when `normalize`, else the row
/// itself. `tokens` is device-accessible. The table's rows are at most
/// 8,192 wide.
void EmbedGgml(const DeviceGgml& table, const std::int32_t* tokens, float* x,
               std::uint32_t rows, float eps, hipStream_t stream,
               bool normalize = true);

}  // namespace gufo::models::muse_glimmer::rocm

#endif  // GUFO_MODELS_MUSE_GLIMMER_HIP_GGML_GEMV_HPP_
