#include "hip/attend.hip.hpp"
#include "hip/device.hip.hpp"
#include "hip/layers.hpp"

namespace gufo::models::muse_glimmer::rocm {
namespace {

/// A partial: each head's maximum and sum, then [head][dim] values.
constexpr std::uint32_t kPartialHead = 2 * kShare;
constexpr std::uint32_t kPartialFloats = kPartialHead + kShare * kHeadDim;

__device__ __forceinline__ State AttendRow(const AttentionArgs& a,
                                           std::uint32_t row, std::uint32_t kv,
                                           std::uint32_t from,
                                           std::uint32_t to) {
  const std::uint16_t* q =
      a.q + ((std::size_t{row} * a.kv_heads + kv) * kShare +
             threadIdx.x % kLanes % 16) *
                kHeadDim;
  return Attend(a.cache, a.kv_heads, q, kv, from, to);
}

__device__ __forceinline__ std::uint32_t FirstKey(const AttentionArgs& a,
                                                  std::uint32_t position) {
  return a.window != 0 && position + 1 > a.window ? position + 1 - a.window : 0;
}

__device__ __forceinline__ float Sigmoid(float x) {
  return 1.0F / (1.0F + expf(-x));
}

/// Task (row, kv head, segment), rows running fastest: the rows of a segment
/// read its keys together.
__global__ void __launch_bounds__(kThreads)
    PartialKernel(AttentionArgs a, std::uint32_t first_segment,
                  std::uint32_t segments) {
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t task = blockIdx.x * kWaves + threadIdx.x / kLanes;
  if (task >= a.rows * a.kv_heads * segments)
    return;
  const std::uint32_t row = task % a.rows;
  const std::uint32_t kv = task / a.rows % a.kv_heads;
  const std::uint32_t index = task / a.rows / a.kv_heads;
  const std::uint32_t position = a.first_position + row;
  const std::uint32_t start = a.segments.Start(first_segment + index);
  const std::uint32_t end = a.segments.Start(first_segment + index + 1);
  const std::uint32_t from = max(FirstKey(a, position), start);
  const std::uint32_t to = min(position + 1, end);
  float* out =
      a.partials + ((std::size_t{row} * a.kv_heads + kv) * segments + index) *
                       kPartialFloats;
  const std::uint32_t sub = lane % 16;
  if (from >= to) {
    if (lane < 16) {
      out[sub] = -INFINITY;
      out[kShare + sub] = 0.0F;
    }
    return;
  }
  const State st = AttendRow(a, row, kv, from, to);
  if (lane < 16) {
    out[sub] = st.top;
    out[kShare + sub] = st.sum;
  }
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
#pragma unroll
    for (std::uint32_t l = 0; l < 8; ++l)
      out[kPartialHead + sub * kHeadDim + d * 16 + 2 * l + lane / 16] =
          st.values[d][l];
  }
}

/// One block per (row, kv head); a thread owns 8 components of one head.
__global__ void __launch_bounds__(kThreads)
    MergeKernel(AttentionArgs a, std::uint32_t segments) {
  const std::uint32_t head = threadIdx.x / 16;
  const std::uint32_t dim = threadIdx.x % 16 * 8;
  const float* in =
      a.partials + std::size_t{blockIdx.x} * segments * kPartialFloats;
  float top = -INFINITY;
  for (std::uint32_t s = 0; s < segments; ++s)
    top = fmaxf(top, in[std::size_t{s} * kPartialFloats + head]);
  float sum = 0.0F;
  float value[8] = {};
  for (std::uint32_t s = 0; s < segments; ++s) {
    const float* part = in + std::size_t{s} * kPartialFloats;
    const float part_sum = part[kShare + head];
    if (part_sum == 0.0F)
      continue;
    const float weight = __builtin_amdgcn_exp2f(part[head] - top);
    sum = fmaf(part_sum, weight, sum);
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i)
      value[i] = fmaf(part[kPartialHead + head * kHeadDim + dim + i], weight,
                      value[i]);
  }
  const std::size_t at =
      (std::size_t{blockIdx.x} * kShare + head) * kHeadDim + dim;
#pragma unroll
  for (std::uint32_t i = 0; i < 8; ++i)
    a.out[at + i] = value[i] / sum * Sigmoid(a.gate[at + i]);
}

/// Task (row, kv head), rows running fastest.
__global__ void __launch_bounds__(kThreads) WholeKernel(AttentionArgs a) {
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t task = blockIdx.x * kWaves + threadIdx.x / kLanes;
  if (task >= a.rows * a.kv_heads)
    return;
  const std::uint32_t row = task % a.rows;
  const std::uint32_t kv = task / a.rows;
  const std::uint32_t position = a.first_position + row;
  const State st = AttendRow(a, row, kv, FirstKey(a, position), position + 1);
  const std::size_t base =
      ((std::size_t{row} * a.kv_heads + kv) * kShare + lane % 16) * kHeadDim;
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
#pragma unroll
    for (std::uint32_t l = 0; l < 8; ++l) {
      const std::size_t at = base + d * 16 + 2 * l + lane / 16;
      a.out[at] = st.values[d][l] / st.sum * Sigmoid(a.gate[at]);
    }
  }
}

}  // namespace

void Attention(const AttentionArgs& a, hipStream_t stream) {
  if (a.rows > kMaxGemvRows) {
    WholeKernel<<<(a.rows * a.kv_heads + kWaves - 1) / kWaves, kThreads, 0,
                  stream>>>(a);
    CheckLaunch("Attention");
    return;
  }
  const std::uint32_t oldest = a.window != 0 && a.first_position + 1 > a.window
                                   ? a.first_position + 1 - a.window
                                   : 0;
  const std::uint32_t first = a.segments.Of(oldest);
  const std::uint32_t segments =
      a.segments.Of(a.first_position + a.rows - 1) - first + 1;
  const std::uint32_t tasks = a.rows * a.kv_heads * segments;
  PartialKernel<<<(tasks + kWaves - 1) / kWaves, kThreads, 0, stream>>>(
      a, first, segments);
  CheckLaunch("Attention partials");
  MergeKernel<<<a.rows * a.kv_heads, kThreads, 0, stream>>>(a, segments);
  CheckLaunch("Attention merge");
}

std::size_t AttentionPartialFloats(std::uint32_t kv_heads,
                                   std::uint32_t max_keys,
                                   const KeySegments& segments) {
  return std::size_t{kMaxGemvRows} * kv_heads * (segments.Of(max_keys) + 2) *
         kPartialFloats;
}

}  // namespace gufo::models::muse_glimmer::rocm
