#ifndef GUFO_MODELS_MUSE_GLIMMER_HIP_DEVICE_HIP_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_HIP_DEVICE_HIP_HPP_

// Device helpers shared by the HIP sources. Blocks have 256 threads: eight
// waves of 32 lanes.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace gufo::models::muse_glimmer::rocm {

inline constexpr std::uint32_t kGroup = 256;  ///< columns per weight scale
inline constexpr std::uint32_t kLanes = 32;
inline constexpr std::uint32_t kThreads = 256;
inline constexpr std::uint32_t kWaves = kThreads / kLanes;

inline void CheckLaunch(const char* what) {
  const hipError_t status = hipGetLastError();
  if (status != hipSuccess)
    throw std::runtime_error(std::string(what) + ": " +
                             hipGetErrorString(status));
}

__device__ __forceinline__ float Half(std::uint16_t bits) {
  return __half2float(__builtin_bit_cast(__half, bits));
}
__device__ __forceinline__ float RoundToHalf(float value) {
  return __half2float(__float2half(value));
}
__device__ __forceinline__ __half SaturateToHalf(float value) {
  return __float2half(fminf(fmaxf(value, -65504.0F), 65504.0F));
}

__device__ __forceinline__ float WaveSum(float v) {
#pragma unroll
  for (int step = 16; step > 0; step /= 2)
    v += __shfl_xor(v, step, 32);
  return v;
}
__device__ __forceinline__ float WaveMax(float v) {
#pragma unroll
  for (int step = 16; step > 0; step /= 2)
    v = fmaxf(v, __shfl_xor(v, step, 32));
  return v;
}

/// Sum and maximum over the block; `scratch` is in LDS.
__device__ __forceinline__ float BlockSum(float v, float* scratch) {
  v = WaveSum(v);
  if (threadIdx.x % kLanes == 0)
    scratch[threadIdx.x / kLanes] = v;
  __syncthreads();
  float sum = 0.0F;
#pragma unroll
  for (std::uint32_t i = 0; i < kWaves; ++i)
    sum += scratch[i];
  __syncthreads();
  return sum;
}
__device__ __forceinline__ float BlockMax(float v, float* scratch) {
  v = WaveMax(v);
  if (threadIdx.x % kLanes == 0)
    scratch[threadIdx.x / kLanes] = v;
  __syncthreads();
  float top = scratch[0];
#pragma unroll
  for (std::uint32_t i = 1; i < kWaves; ++i)
    top = fmaxf(top, scratch[i]);
  __syncthreads();
  return top;
}

/// The trained activation scale of a row whose largest magnitude is `top`.
__device__ __forceinline__ float ActivationScale(float top) {
  return RoundToHalf(fmaxf(top / 127.0F, 0x1p-24F));
}

/// Called by a whole wave: lane l holds columns 8 l .. 8 l + 7 of group `g`.
/// `codes` and `sums` are the row's (DeviceActivations).
__device__ __forceinline__ void StoreActivationGroup(const float (&values)[8],
                                                     float scale,
                                                     std::uint32_t g,
                                                     std::uint32_t* codes,
                                                     float* sums) {
  const std::uint32_t lane = threadIdx.x % kLanes;
  std::uint32_t words[2] = {0, 0};
  int sum = 0;
#pragma unroll
  for (std::uint32_t i = 0; i < 8; ++i) {
    const int code = static_cast<int>(
        fminf(fmaxf(rintf(values[i] / scale), -127.0F), 127.0F));
    words[i % 2] |= (static_cast<std::uint32_t>(code) & 0xFFU) << (8 * (i / 2));
    sum += code;
  }
  codes[(g * kLanes + lane) * 2] = words[0];
  codes[(g * kLanes + lane) * 2 + 1] = words[1];
#pragma unroll
  for (int step = 16; step > 0; step /= 2)
    sum += __shfl_xor(sum, step, 32);
  if (lane == 0)
    sums[g] = static_cast<float>(sum);
}

}  // namespace gufo::models::muse_glimmer::rocm

#endif  // GUFO_MODELS_MUSE_GLIMMER_HIP_DEVICE_HIP_HPP_
