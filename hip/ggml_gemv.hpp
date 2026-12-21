#ifndef GUFO_MODELS_MUSE_GLIMMER_HIP_GGML_GEMV_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_HIP_GGML_GEMV_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>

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

/// A matrix of a GGUF file in device memory. For `ProjectGgml`, 256-column
/// units of kRowGroup rows are stored together (`GroupRows`), so a block reads
/// one contiguous stream; for `EmbedGgml`, rows are in file order.
struct DeviceGgml {
  std::uint32_t rows{0};
  std::uint32_t cols{0};
  GgmlKind kind{GgmlKind::kF32};
  const std::uint8_t* data{nullptr};
};

/// One GGUF matrix to multiply by and where its result goes.
struct GgmlProjection {
  const DeviceGgml& w;
  float* y;  ///< [activation rows][w.rows]
};

/// y = x W^T for `rows` rows of FP32 activations x [rows][w.cols], giving
/// y [rows][w.rows]. Up to kMaxGemvRows rows use one FP16-WMMA pass over the
/// weights and are bit-identical across batch sizes 1..kMaxGemvRows; longer
/// batches use a 128x128 tiled FP16-WMMA prefill GEMM. Projections of the same
/// GgmlKind are fused into one launch.
void ProjectGgml(std::span<const GgmlProjection> projections, const float* x,
                 std::uint32_t rows, hipStream_t stream);

inline void ProjectGgml(std::initializer_list<GgmlProjection> projections,
                        const float* x, std::uint32_t rows,
                        hipStream_t stream) {
  ProjectGgml(std::span(projections.begin(), projections.size()), x, rows,
              stream);
}

inline void ProjectGgml(const DeviceGgml& w, const float* x, float* y,
                        std::uint32_t rows, hipStream_t stream) {
  const GgmlProjection one{.w = w, .y = y};
  ProjectGgml(std::span(&one, 1), x, rows, stream);
}

/// x[r] = rms(row tokens[r] of `table`) when `normalize`, else the row
/// itself. `tokens` is device-accessible. `table` is in file (row-major) order
/// and at most 8,192 wide.
void EmbedGgml(const DeviceGgml& table, const std::int32_t* tokens, float* x,
               std::uint32_t rows, float eps, hipStream_t stream,
               bool normalize = true);

}  // namespace gufo::models::muse_glimmer::rocm

#endif  // GUFO_MODELS_MUSE_GLIMMER_HIP_GGML_GEMV_HPP_
