#include "hip/device.hip.hpp"
#include "hip/layers.hpp"

namespace gufo::models::muse_glimmer::rocm {
namespace {

using v8f = float __attribute__((ext_vector_type(8)));
using v16h = _Float16 __attribute__((ext_vector_type(16)));

constexpr std::uint32_t kSlices = kHeadDim / 16;
constexpr std::uint32_t kTileValues = kKeyTile * kHeadDim;
/// A partial: each head's maximum and sum, then [head][dim] values.
constexpr std::uint32_t kPartialHead = 2 * kShare;
constexpr std::uint32_t kPartialFloats = kPartialHead + kShare * kHeadDim;

__device__ __forceinline__ v16h Load(const std::uint16_t* at) {
  const auto* source = reinterpret_cast<const uint4*>(at);
  const uint4 parts[2] = {source[0], source[1]};
  v16h out;
  __builtin_memcpy(&out, parts, sizeof(out));
  return out;
}

/// Running softmax of the 16 queries of one token and KV head: lane `sub`
/// (twice per wave) holds query head `sub`, and element l of values[d] is
/// component 16 d + 2 l + half.
struct State {
  float top;
  float sum;
  v8f values[kSlices];
};

/// Attends positions [from, to) and those only.
__device__ __forceinline__ State Attend(const AttentionArgs& a,
                                        std::uint32_t row, std::uint32_t kv,
                                        std::uint32_t from, std::uint32_t to) {
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t sub = lane % 16;
  const std::uint32_t half = lane / 16;
  State st;
  st.top = -INFINITY;
  st.sum = 0.0F;
  v16h query[kSlices];
  const std::uint16_t* q =
      a.q + ((std::size_t{row} * a.kv_heads + kv) * kShare + sub) * kHeadDim;
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
    st.values[d] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    query[d] = Load(q + d * 16);
  }
  for (std::uint32_t tile = from / kKeyTile; tile * kKeyTile < to; ++tile) {
    const std::size_t base =
        (std::size_t{tile % a.cache.ring_tiles} * a.kv_heads + kv) *
        kTileValues;
    const std::uint16_t* k = a.cache.k + base + sub * kHeadDim;
    const std::uint16_t* v = a.cache.v + base + sub * kKeyTile;
    v8f score{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
    for (std::uint32_t d = 0; d < kSlices; ++d)
      score = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Load(k + d * 16),
                                                         query[d], score);
    // Element l is the score of key 2 l + half for head `sub`.
    float top = st.top;
#pragma unroll
    for (std::uint32_t l = 0; l < 8; ++l) {
      const std::uint32_t key = tile * kKeyTile + 2 * l + half;
      if (key < from || key >= to)
        score[l] = -INFINITY;
      top = fmaxf(top, score[l]);
    }
    top = fmaxf(top, __shfl_xor(top, 16, 32));
    const float decay = __builtin_amdgcn_exp2f(st.top - top);
    st.top = top;
    _Float16 mine[8];
    float sum = 0.0F;
#pragma unroll
    for (std::uint32_t l = 0; l < 8; ++l) {
      const float p = __builtin_amdgcn_exp2f(score[l] - top);
      sum += p;
      mine[l] = static_cast<_Float16>(p);
    }
    sum += __shfl_xor(sum, 16, 32);
    st.sum = fmaf(st.sum, decay, sum);
    v16h weights;
#pragma unroll
    for (std::uint32_t n = 0; n < 4; ++n) {
      std::uint32_t own;
      __builtin_memcpy(&own, &mine[2 * n], 4);
      const auto other =
          static_cast<std::uint32_t>(__shfl_xor(static_cast<int>(own), 16, 32));
      const std::uint32_t even = half == 0 ? own : other;
      const std::uint32_t odd = half == 0 ? other : own;
      const std::uint32_t words[2] = {(even & 0xFFFFU) | (odd << 16),
                                      (even >> 16) | (odd & 0xFFFF0000U)};
      _Float16 four[4];
      __builtin_memcpy(four, words, 8);
#pragma unroll
      for (std::uint32_t i = 0; i < 4; ++i)
        weights[4 * n + i] = four[i];
    }
#pragma unroll
    for (std::uint32_t d = 0; d < kSlices; ++d)
      st.values[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
          Load(v + d * 16 * kKeyTile), weights, st.values[d] * decay);
  }
  return st;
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
  const std::uint32_t start = (first_segment + index) * a.segment;
  const std::uint32_t from = max(FirstKey(a, position), start);
  const std::uint32_t to = min(position + 1, start + a.segment);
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
  const State st = Attend(a, row, kv, from, to);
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
  const State st = Attend(a, row, kv, FirstKey(a, position), position + 1);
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
  const std::uint32_t first = oldest / a.segment;
  const std::uint32_t segments =
      (a.first_position + a.rows - 1) / a.segment - first + 1;
  const std::uint32_t tasks = a.rows * a.kv_heads * segments;
  PartialKernel<<<(tasks + kWaves - 1) / kWaves, kThreads, 0, stream>>>(
      a, first, segments);
  CheckLaunch("Attention partials");
  MergeKernel<<<a.rows * a.kv_heads, kThreads, 0, stream>>>(a, segments);
  CheckLaunch("Attention merge");
}

std::size_t AttentionPartialFloats(std::uint32_t kv_heads,
                                   std::uint32_t max_keys,
                                   std::uint32_t segment) {
  return std::size_t{kMaxGemvRows} * kv_heads * (max_keys / segment + 2) *
         kPartialFloats;
}

}  // namespace gufo::models::muse_glimmer::rocm
