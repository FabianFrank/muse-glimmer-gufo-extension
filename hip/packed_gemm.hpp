#ifndef GUFO_MODELS_MUSE_GLIMMER_HIP_PACKED_GEMM_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_HIP_PACKED_GEMM_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

#include "hip/packed_gemv.hpp"

namespace gufo::models::muse_glimmer::rocm {

/// y [rows][w.rows] = x W^T for prefill batches, on the integer matrix cores.
/// The same exact products as LaunchPackedGemv, added in another order, so
/// the two differ in the last bits. `sweep` is the number of 128-token tiles
/// a block of weight rows serves before the next block; it does not change
/// the result. Returns false without launching for unsupported shapes.
[[nodiscard]] bool LaunchPackedGemm(const DeviceMatrix& w,
                                    const DeviceActivations& x, float* y,
                                    std::uint32_t rows, hipStream_t stream,
                                    std::uint32_t sweep = 2);

/// y [rows][w.rows] = x W^T with the kernel for the number of rows. Throws
/// for unsupported shapes.
void Project(const DeviceMatrix& w, const DeviceActivations& x, float* y,
             std::uint32_t rows, hipStream_t stream);

}  // namespace gufo::models::muse_glimmer::rocm

#endif  // GUFO_MODELS_MUSE_GLIMMER_HIP_PACKED_GEMM_HPP_
