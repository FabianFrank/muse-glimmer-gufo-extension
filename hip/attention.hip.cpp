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

constexpr std::uint32_t kKStride = kHeadDim + 8;  // 136 halfs (4 mod 32 banks)
constexpr std::uint32_t kVStride = kKeyTile + 8;  // 24 halfs (12 mod 32 banks)

/// Attends one 16-key tile staged in LDS for 16 query heads of one row.
__device__ __forceinline__ void AttendTile(
    const std::uint16_t (&s_k)[kKeyTile][kKStride],
    const std::uint16_t (&s_v)[kHeadDim][kVStride],
    const v16h (&query)[kSlices], State* st, std::uint32_t first,
    std::uint32_t from, std::uint32_t to) {
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t sub = lane % 16;
  const std::uint32_t half = lane / 16;
  const std::uint16_t* k = s_k[sub];
  v8f score{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d)
    score = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Load(k + d * 16),
                                                       query[d], score);
  float top = st->top;
#pragma unroll
  for (std::uint32_t l = 0; l < 8; ++l) {
    const std::uint32_t key = first + 2 * l + half;
    if (key < from || key >= to)
      score[l] = -INFINITY;
    top = fmaxf(top, score[l]);
  }
  top = fmaxf(top, __shfl_xor(top, 16, 32));
  const float decay = __builtin_amdgcn_exp2f(st->top - top);
  st->top = top;
  _Float16 mine[8];
  float sum = 0.0F;
#pragma unroll
  for (std::uint32_t l = 0; l < 8; ++l) {
    const float p = __builtin_amdgcn_exp2f(score[l] - top);
    sum += p;
    mine[l] = static_cast<_Float16>(p);
  }
  sum += __shfl_xor(sum, 16, 32);
  st->sum = fmaf(st->sum, decay, sum);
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
  if (first >= from && first + kKeyTile <= to) {
#pragma unroll
    for (std::uint32_t d = 0; d < kSlices; ++d)
      st->values[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
          Load(s_v[d * 16 + sub]), weights, st->values[d] * decay);
  } else {
    v8u keep;
#pragma unroll
    for (std::uint32_t n = 0; n < 8; ++n) {
      const std::uint32_t key = first + 2 * n;
      keep[n] = (key >= from && key < to ? 0xFFFFU : 0U) |
                (key + 1 >= from && key + 1 < to ? 0xFFFF0000U : 0U);
    }
#pragma unroll
    for (std::uint32_t d = 0; d < kSlices; ++d) {
      const v16h kept = __builtin_bit_cast(
          v16h, __builtin_bit_cast(v8u, Load(s_v[d * 16 + sub])) & keep);
      st->values[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
          kept, weights, st->values[d] * decay);
    }
  }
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

/// Multi-row partial: block (row group of up to 8, kv head, segment). All waves
/// share each 16-key K/V tile through double-buffered LDS, preserving exact
/// per-row bits.
__global__ void __launch_bounds__(kThreads)
    PartialSharedKernel(AttentionArgs a, std::uint32_t first_segment,
                        std::uint32_t segments) {
  __shared__ std::uint16_t s_k[2][kKeyTile][kKStride];
  __shared__ std::uint16_t s_v[2][kHeadDim][kVStride];

  const std::uint32_t row_groups = (a.rows + kWaves - 1) / kWaves;
  const std::uint32_t row0 = (blockIdx.x % row_groups) * kWaves;
  const std::uint32_t kv = blockIdx.x / row_groups % a.kv_heads;
  const std::uint32_t index = blockIdx.x / row_groups / a.kv_heads;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t wave = tid / kLanes;
  const std::uint32_t lane = tid % kLanes;
  const std::uint32_t sub = lane % 16;
  const std::uint32_t half = lane / 16;
  const std::uint32_t row = row0 + wave;
  const bool live = row < a.rows;

  const std::uint32_t start = a.segments.Start(first_segment + index);
  const std::uint32_t end = a.segments.Start(first_segment + index + 1);
  const std::uint32_t last_row = min(row0 + kWaves - 1, a.rows - 1);
  const std::uint32_t block_from =
      max(FirstKey(a, a.first_position + row0), start);
  const std::uint32_t block_to = min(a.first_position + last_row + 1, end);

  float* out =
      live ? a.partials +
                 ((std::size_t{row} * a.kv_heads + kv) * segments + index) *
                     kPartialFloats
           : nullptr;
  if (block_from >= block_to) {
    if (live && lane < 16) {
      out[sub] = -INFINITY;
      out[kShare + sub] = 0.0F;
    }
    return;
  }

  const std::uint32_t position = a.first_position + (live ? row : last_row);
  const std::uint32_t from = max(FirstKey(a, position), start);
  const std::uint32_t to = min(position + 1, end);
  const bool active = live && from < to;

  v16h query[kSlices];
  State st;
  st.top = -INFINITY;
  st.sum = 0.0F;
  const std::uint16_t* q_ptr =
      a.q + ((std::size_t{live ? row : 0} * a.kv_heads + kv) * kShare + sub) *
                kHeadDim;
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
    st.values[d] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    query[d] = Load(q_ptr + d * 16);
  }

  const std::uint32_t first_tile = block_from / kKeyTile;
  const std::uint32_t end_tile = (block_to + kKeyTile - 1) / kKeyTile;
  const std::uint32_t k_slot = tid / (kHeadDim / 8);
  const std::uint32_t k_col = (tid % (kHeadDim / 8)) * 8;
  const std::uint32_t v_dim = tid / (kKeyTile / 8);
  const std::uint32_t v_slot = (tid % (kKeyTile / 8)) * 8;

  uint4 k_next, v_next;
  const auto fetch = [&](std::uint32_t tile) {
    const std::size_t base =
        (std::size_t{tile % a.cache.ring_tiles} * a.kv_heads + kv) *
        kTileValues;
    k_next = reinterpret_cast<const uint4*>(a.cache.k + base)[tid];
    v_next = reinterpret_cast<const uint4*>(a.cache.v + base)[tid];
  };
  const auto commit = [&](std::uint32_t stage) {
    *reinterpret_cast<uint4*>(&s_k[stage][k_slot][k_col]) = k_next;
    *reinterpret_cast<uint4*>(&s_v[stage][v_dim][v_slot]) = v_next;
  };

  fetch(first_tile);
  commit(0);
  if (first_tile + 1 < end_tile)
    fetch(first_tile + 1);

  for (std::uint32_t tile = first_tile; tile < end_tile; ++tile) {
    const std::uint32_t stage = (tile - first_tile) & 1U;
    __syncthreads();
    if (tile + 1 < end_tile)
      commit(stage ^ 1U);
    if (tile + 2 < end_tile)
      fetch(tile + 2);
    __builtin_amdgcn_sched_barrier(0);

    const std::uint32_t first = tile * kKeyTile;
    if (!active || first >= to || first + kKeyTile <= from)
      continue;
    AttendTile(s_k[stage], s_v[stage], query, &st, first, from, to);
  }

  if (!live)
    return;
  if (!active) {
    if (lane < 16) {
      out[sub] = -INFINITY;
      out[kShare + sub] = 0.0F;
    }
    return;
  }
  if (lane < 16) {
    out[sub] = st.top;
    out[kShare + sub] = st.sum;
  }
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
#pragma unroll
    for (std::uint32_t l = 0; l < 8; ++l)
      out[kPartialHead + sub * kHeadDim + d * 16 + 2 * l + half] =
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

/// Block (row group of 8, kv head): all 8 waves share each 16-key K/V tile
/// through double-buffered LDS, reducing global KV reads by 8x during prefill.
__global__ void __launch_bounds__(kThreads) WholeKernel(AttentionArgs a) {
  __shared__ std::uint16_t s_k[2][kKeyTile][kKStride];
  __shared__ std::uint16_t s_v[2][kHeadDim][kVStride];

  const std::uint32_t row_blocks = (a.rows + kWaves - 1) / kWaves;
  const std::uint32_t row0 = (blockIdx.x % row_blocks) * kWaves;
  const std::uint32_t kv = blockIdx.x / row_blocks;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t wave = tid / kLanes;
  const std::uint32_t lane = tid % kLanes;
  const std::uint32_t sub = lane % 16;
  const std::uint32_t half = lane / 16;
  const std::uint32_t row = row0 + wave;
  const bool live = row < a.rows;

  const std::uint32_t last_row = min(row0 + kWaves - 1, a.rows - 1);
  const std::uint32_t first_tile =
      FirstKey(a, a.first_position + row0) / kKeyTile;
  const std::uint32_t end_tile =
      (a.first_position + last_row + kKeyTile) / kKeyTile;

  const std::uint32_t position = a.first_position + (live ? row : last_row);
  const std::uint32_t from = FirstKey(a, position);
  const std::uint32_t to = position + 1;

  v16h query[kSlices];
  State st;
  st.top = -INFINITY;
  st.sum = 0.0F;
  const std::uint16_t* q_ptr =
      a.q + ((std::size_t{live ? row : 0} * a.kv_heads + kv) * kShare + sub) *
                kHeadDim;
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
    st.values[d] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    query[d] = Load(q_ptr + d * 16);
  }

  // Each of the 256 threads loads one uint4 (8 halfs) of K and one of V.
  const std::uint32_t k_slot = tid / (kHeadDim / 8);
  const std::uint32_t k_col = (tid % (kHeadDim / 8)) * 8;
  const std::uint32_t v_dim = tid / (kKeyTile / 8);
  const std::uint32_t v_slot = (tid % (kKeyTile / 8)) * 8;

  uint4 k_next, v_next;
  const auto fetch = [&](std::uint32_t tile) {
    const std::size_t base =
        (std::size_t{tile % a.cache.ring_tiles} * a.kv_heads + kv) *
        kTileValues;
    k_next = reinterpret_cast<const uint4*>(a.cache.k + base)[tid];
    v_next = reinterpret_cast<const uint4*>(a.cache.v + base)[tid];
  };
  const auto commit = [&](std::uint32_t stage) {
    *reinterpret_cast<uint4*>(&s_k[stage][k_slot][k_col]) = k_next;
    *reinterpret_cast<uint4*>(&s_v[stage][v_dim][v_slot]) = v_next;
  };

  if (first_tile < end_tile) {
    fetch(first_tile);
    commit(0);
    if (first_tile + 1 < end_tile)
      fetch(first_tile + 1);
  }

  for (std::uint32_t tile = first_tile; tile < end_tile; ++tile) {
    const std::uint32_t stage = (tile - first_tile) & 1U;
    __syncthreads();
    if (tile + 1 < end_tile)
      commit(stage ^ 1U);
    if (tile + 2 < end_tile)
      fetch(tile + 2);
    __builtin_amdgcn_sched_barrier(0);

    const std::uint32_t first = tile * kKeyTile;
    if (!live || first >= to || first + kKeyTile <= from)
      continue;
    AttendTile(s_k[stage], s_v[stage], query, &st, first, from, to);
  }

  if (!live)
    return;
  const std::size_t base =
      ((std::size_t{row} * a.kv_heads + kv) * kShare + sub) * kHeadDim;
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
#pragma unroll
    for (std::uint32_t l = 0; l < 8; ++l) {
      const std::size_t at = base + d * 16 + 2 * l + half;
      a.out[at] = st.values[d][l] / st.sum * Sigmoid(a.gate[at]);
    }
  }
}

}  // namespace

void Attention(const AttentionArgs& a, hipStream_t stream) {
  if (a.rows > kMaxGemvRows) {
    const std::uint32_t row_blocks = (a.rows + kWaves - 1) / kWaves;
    WholeKernel<<<row_blocks * a.kv_heads, kThreads, 0, stream>>>(a);
    CheckLaunch("Attention");
    return;
  }
  const std::uint32_t oldest = a.window != 0 && a.first_position + 1 > a.window
                                   ? a.first_position + 1 - a.window
                                   : 0;
  const std::uint32_t first = a.segments.Of(oldest);
  const std::uint32_t segments =
      a.segments.Of(a.first_position + a.rows - 1) - first + 1;
  if (a.rows > 1) {
    const std::uint32_t row_groups = (a.rows + kWaves - 1) / kWaves;
    PartialSharedKernel<<<row_groups * a.kv_heads * segments, kThreads, 0,
                          stream>>>(a, first, segments);
  } else {
    const std::uint32_t tasks = a.rows * a.kv_heads * segments;
    PartialKernel<<<(tasks + kWaves - 1) / kWaves, kThreads, 0, stream>>>(
        a, first, segments);
  }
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
