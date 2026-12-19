// The matrix product and the attention follow the Gemma 4 extension's
// (hip/half_gemm.hip.cpp and vision/encoder.hip).
#include "vision/kernels.hpp"

#include <hip/hip_fp16.h>

#include <stdexcept>

#include "hip/device.hip.hpp"

namespace gufo::models::muse_glimmer::vision {
namespace {

using rocm::BlockSum;
using rocm::CheckLaunch;
using rocm::kLanes;
using rocm::kThreads;
using rocm::kWaves;

using Half16 = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using Float8 = __attribute__((__vector_size__(8 * sizeof(float)))) float;

/// Lane L holds row L % 16 of `a` and column L % 16 of `b`, 16 contiguous
/// values each. Element i of the sum is row 2 i + L / 16, column L % 16.
__device__ __forceinline__ Float8 Wmma(Half16 a, Half16 b, Float8 c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
template<class T>
__device__ __forceinline__ Half16 Load16(const T* at) {
  uint4 words[2] = {reinterpret_cast<const uint4*>(at)[0],
                    reinterpret_cast<const uint4*>(at)[1]};
  Half16 out;
  __builtin_memcpy(&out, words, sizeof(out));
  return out;
}
__device__ __forceinline__ std::uint16_t Saturated(float value) {
  return __builtin_bit_cast(std::uint16_t, rocm::SaturateToHalf(value));
}
/// Orders a wave's LDS accesses; waves never share what it guards.
__device__ __forceinline__ void WaveFence() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
  __builtin_amdgcn_wave_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

dim3 BlocksOf(std::size_t values) {
  return dim3(static_cast<unsigned>((values + kThreads - 1) / kThreads));
}

__global__ void PatchifyKernel(const std::uint8_t* pixels,
                               const std::uint32_t* order, std::uint16_t* half,
                               std::uint32_t count, std::uint32_t across,
                               std::uint32_t size, std::uint32_t padded) {
  const std::uint32_t i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= count * padded)
    return;
  const std::uint32_t patch = order[i / padded];
  const std::uint32_t e = i % padded;
  float value = 0.0F;
  if (patch != kNoPatch && e < 3 * size * size) {
    const std::uint32_t row = patch / across * size + e / size % size;
    const std::uint32_t column = patch % across * size + e % size;
    const std::uint8_t pixel =
        pixels[(std::size_t{row} * across * size + column) * 3 +
               e / (size * size)];
    value = static_cast<float>(pixel) / 127.5F - 1.0F;
  }
  half[i] = Saturated(value);
}

/// Normalizes the values `at(j)` of one row, j < width, into `put(j, v)`.
template<class At, class Put>
__device__ __forceinline__ void NormRow(std::uint32_t width, const float* gain,
                                        const float* bias, float eps,
                                        float* scratch, At at, Put put) {
  const auto n = static_cast<float>(width);
  float sum = 0.0F;
  for (std::uint32_t j = threadIdx.x; j < width; j += kThreads)
    sum += at(j);
  const float mean = BlockSum(sum, scratch) / n;
  sum = 0.0F;
  for (std::uint32_t j = threadIdx.x; j < width; j += kThreads)
    sum += (at(j) - mean) * (at(j) - mean);
  const float scale = 1.0F / sqrtf(BlockSum(sum, scratch) / n + eps);
  for (std::uint32_t j = threadIdx.x; j < width; j += kThreads)
    put(j, (at(j) - mean) * scale * gain[j] + bias[j]);
}

__global__ void EmbedKernel(const float* patches, const std::uint32_t* order,
                            const PositionTap* taps, const float* table,
                            const float* gain, const float* bias, float eps,
                            float* x, std::uint32_t width) {
  __shared__ float scratch[kWaves];
  const std::uint32_t slot = blockIdx.x;
  const bool live = order[slot] != kNoPatch;
  const float* in = patches + std::size_t{slot} * width;
  float* out = x + std::size_t{slot} * width;
  const PositionTap* tap = taps + std::size_t{slot} * 4;
  NormRow(
      width, gain, bias, eps, scratch,
      [&](std::uint32_t j) {
        float value = in[j];
#pragma unroll
        for (int i = 0; i < 4; ++i)
          value += tap[i].weight * table[std::size_t{tap[i].row} * width + j];
        return value;
      },
      [&](std::uint32_t j, float value) { out[j] = live ? value : 0.0F; });
}

__global__ void LayerNormKernel(const float* x, const float* gain,
                                const float* bias, float eps,
                                std::uint16_t* half, std::uint32_t width) {
  __shared__ float scratch[kWaves];
  const std::size_t base = std::size_t{blockIdx.x} * width;
  NormRow(
      width, gain, bias, eps, scratch,
      [&](std::uint32_t j) { return x[base + j]; },
      [&](std::uint32_t j, float value) { half[base + j] = Saturated(value); });
}

__device__ __forceinline__ float Gelu(float x) {
  return 0.5F * x * (1.0F + erff(x * 0.70710678F));
}
/// Two values as saturated binary16.
__device__ __forceinline__ std::uint32_t Pack(float low, float high) {
  return std::uint32_t{Saturated(low)} | std::uint32_t{Saturated(high)} << 16;
}

/// Weight rows of a block; they are stored together.
constexpr int kRows = int(rocm::kRowGroup);
constexpr int kTokens = 128;    ///< Activation rows of a block.
constexpr int kWaveRows = 2;    ///< 16-row tiles of a wave.
constexpr int kWaveTokens = 4;  ///< 16-token tiles of a wave.
static_assert(kRows * kTokens ==
              int(kWaves) * kWaveRows * kWaveTokens * 16 * 16);
/// 16-byte chunks of a stage of kGemmTile columns: of one row, and of one
/// side's rows for each thread.
constexpr int kChunks = int(kGemmTile) / 8;
constexpr int kOwn = kRows * kChunks / int(kThreads);
static_assert(kRows == kTokens);
/// Unlike uint4, the compiler keeps arrays of these in registers.
using Chunk = std::uint32_t __attribute__((ext_vector_type(4)));

/// What a product does with its rows; see kernels.hpp.
enum class Finish { kStore, kAdd, kGelu };

/// `out` is FP32, or binary16 for kGelu.
template<Finish kFinish>
__global__ void __launch_bounds__(kThreads)
    MultiplyKernel(const std::uint16_t* __restrict__ weights,
                   const float* __restrict__ bias,
                   const std::uint16_t* __restrict__ half,
                   void* __restrict__ out, std::uint32_t count, std::uint32_t m,
                   std::uint32_t k) {
  // Two stages: one in use while the next is written. Permuting a row's chunks
  // spreads a fragment's read, one row per lane, over the banks.
  __shared__ Chunk lds[2][2][kRows][kChunks];
  const auto bank = [](int row, int chunk) { return chunk ^ ((row >> 1) & 3); };
  const int thread = static_cast<int>(threadIdx.x);
  const int lane = thread % int(kLanes);
  const int wave = thread / int(kLanes);
  const int wave_rows = wave / 2 * kWaveRows * 16;
  const int wave_tokens = wave % 2 * kWaveTokens * 16;
  const std::size_t first_row = std::size_t{blockIdx.y} * kRows;
  const std::size_t first_token = std::size_t{blockIdx.x} * kTokens;

  // Rows past the end repeat the last one; their results are not stored.
  const int tall = min(kRows, static_cast<int>(m - first_row));
  const auto* from = reinterpret_cast<const Chunk*>(weights + first_row * k);
  const auto* in = reinterpret_cast<const Chunk*>(half);
  const int stages = static_cast<int>(k / kGemmTile);
  Chunk next[2][kOwn];
  const auto fetch = [&](int stage) {
#pragma unroll
    for (int i = 0; i < kOwn; ++i) {
      const int at = i * int(kThreads) + thread;
      const int row = at / kChunks;
      next[0][i] =
          from[(std::size_t(stage) * tall + min(row, tall - 1)) * kChunks +
               at % kChunks];
      next[1][i] = in[min(first_token + row, std::size_t{count} - 1) * (k / 8) +
                      stage * kChunks + at % kChunks];
    }
  };
  const auto commit = [&](int stage) {
#pragma unroll
    for (int i = 0; i < kOwn; ++i) {
      const int at = i * int(kThreads) + thread;
      const int row = at / kChunks;
#pragma unroll
      for (int side = 0; side < 2; ++side)
        lds[stage % 2][side][row][bank(row, at % kChunks)] = next[side][i];
    }
  };

  Float8 sums[kWaveRows][kWaveTokens] = {};
  fetch(0);
  commit(0);
  if (stages > 1)
    fetch(1);
  for (int stage = 0; stage < stages; ++stage) {
    __syncthreads();
    if (stage + 1 < stages)
      commit(stage + 1);
    if (stage + 2 < stages)
      fetch(stage + 2);
    // Keeps the loads above the products, which then hide their latency.
    __builtin_amdgcn_sched_barrier(0);
    const auto fragment = [&](int side, int row, int part) {
      const Chunk* at = lds[stage % 2][side][row];
      const Chunk words[2] = {at[bank(row, part * 2)],
                              at[bank(row, part * 2 + 1)]};
      Half16 value;
      __builtin_memcpy(&value, words, sizeof(value));
      return value;
    };
#pragma unroll
    for (int part = 0; part < kChunks / 2; ++part) {
      Half16 a[kWaveRows];
#pragma unroll
      for (int i = 0; i < kWaveRows; ++i)
        a[i] = fragment(0, wave_rows + i * 16 + lane % 16, part);
#pragma unroll
      for (int j = 0; j < kWaveTokens; ++j) {
        const Half16 b = fragment(1, wave_tokens + j * 16 + lane % 16, part);
#pragma unroll
        for (int i = 0; i < kWaveRows; ++i)
          sums[i][j] = Wmma(a[i], b, sums[i][j]);
      }
    }
  }
  __syncthreads();

  // Transposed through LDS so that a store covers 32 outputs of one token, a
  // whole cache line. The padding spreads the writes over the banks.
  constexpr int kStride = 36;
  static_assert(sizeof(lds) >= kWaves * 16 * kStride * sizeof(float));
  float* scratch = reinterpret_cast<float*>(lds) + wave * 16 * kStride;
#pragma unroll
  for (int i = 0; i < kWaveRows; i += 2) {
#pragma unroll
    for (int j = 0; j < kWaveTokens; ++j) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int at = lane % 16 * kStride + 2 * e + lane / 16;
        scratch[at] = sums[i][j][e];
        scratch[at + 16] = sums[i + 1][j][e];
      }
      WaveFence();
      const std::size_t token = first_token + wave_tokens + j * 16 + lane / 2;
      const std::size_t row = first_row + wave_rows + i * 16;
      if (token < count && row < m) {
        const int half_line = lane % 2 * 16;
        const auto* line = reinterpret_cast<const float4*>(
            scratch + lane / 2 * kStride + half_line);
        const std::size_t at = token * m + row + half_line;
        const auto* add =
            bias != nullptr
                ? reinterpret_cast<const float4*>(bias + row + half_line)
                : nullptr;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          float4 value = line[q];
          if (add != nullptr)
            value += add[q];
          if constexpr (kFinish == Finish::kGelu) {
            reinterpret_cast<uint2*>(static_cast<std::uint16_t*>(out) + at)[q] =
                make_uint2(Pack(Gelu(value.x), Gelu(value.y)),
                           Pack(Gelu(value.z), Gelu(value.w)));
          } else {
            auto* to = reinterpret_cast<float4*>(static_cast<float*>(out) + at);
            if constexpr (kFinish == Finish::kAdd)
              value += to[q];
            to[q] = value;
          }
        }
      }
      WaveFence();
    }
  }
}

/// One head of kLanes slots: a wave each for queries, keys and values, a lane
/// per slot, so that every load and store covers whole cache lines.
__global__ void __launch_bounds__(3 * kLanes)
    PlaceQkvKernel(const float* qkv, const float* bias,
                   const std::uint32_t* order, const float2* turns,
                   std::uint32_t across, std::uint16_t* q, std::uint16_t* k,
                   std::uint16_t* v, std::uint32_t slots, std::uint32_t first,
                   std::uint32_t count, std::uint32_t heads) {
  const std::uint32_t row = blockIdx.y * kLanes + threadIdx.x % kLanes;
  if (row >= count)
    return;
  const std::uint32_t head = blockIdx.x;
  const std::uint32_t part = threadIdx.x / kLanes;
  const std::uint32_t width = heads * kHeadDim;
  const std::size_t column = part * width + head * kHeadDim;
  const auto* in = reinterpret_cast<const float4*>(
      qkv + std::size_t{row} * 3 * width + column);
  const auto* add = reinterpret_cast<const float4*>(bias + column);
  float value[kHeadDim];
#pragma unroll
  for (std::uint32_t i = 0; i < kHeadDim / 4; ++i) {
    const float4 four = in[i] + add[i];
    value[4 * i] = four.x;
    value[4 * i + 1] = four.y;
    value[4 * i + 2] = four.z;
    value[4 * i + 3] = four.w;
  }
  const std::uint32_t slot = first + row;
  if (part == 2) {
#pragma unroll
    for (std::uint32_t d = 0; d < kHeadDim; ++d)
      v[(std::size_t{head} * kHeadDim + d) * slots + slot] =
          Saturated(value[d]);
    return;
  }
  const std::uint32_t patch = order[slot] == kNoPatch ? 0 : order[slot];
  constexpr std::uint32_t kPairs = kHeadDim / 2;
  const float scale = part == 0 ? 1.0F / sqrtf(float(kHeadDim)) : 1.0F;
#pragma unroll
  for (std::uint32_t pair = 0; pair < kPairs; ++pair) {
    const std::uint32_t position =
        pair < kAxisPairs ? patch % across : patch / across;
    const float2 turn = turns[position * kAxisPairs + pair % kAxisPairs];
    const float low = value[pair];
    const float high = value[pair + kPairs];
    value[pair] = (low * turn.x + -high * turn.y) * scale;
    value[pair + kPairs] = (high * turn.x + low * turn.y) * scale;
  }
  auto* to = reinterpret_cast<uint4*>(
      (part == 0 ? q : k) + (std::size_t{head} * slots + slot) * kHeadDim);
#pragma unroll
  for (std::uint32_t i = 0; i < kHeadDim / 8; ++i) {
    const float* from = value + 8 * i;
    to[i] = make_uint4(Pack(from[0], from[1]), Pack(from[2], from[3]),
                       Pack(from[4], from[5]), Pack(from[6], from[7]));
  }
}

constexpr std::uint32_t kAttendWaves = kSlotTile / 16;
constexpr std::uint32_t kDimTiles = kHeadDim / 16;

/// Each wave takes 16 queries of one head over kSlotTile keys at a time,
/// keeping the softmax's running maximum and sum.
__global__ void __launch_bounds__(kLanes* kAttendWaves)
    AttendKernel(const std::uint16_t* q, const std::uint16_t* k,
                 const std::uint16_t* v, const std::uint32_t* order,
                 const uint2* windows, std::uint16_t* half, std::uint32_t slots,
                 std::uint32_t heads) {
  constexpr std::uint32_t kKeyTiles = kSlotTile / 16;
  __shared__ __align__(16) __half weights[kAttendWaves][16][kSlotTile + 8];
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t wave = threadIdx.x / kLanes;
  const std::uint32_t row = lane % 16;
  const std::uint32_t upper = lane / 16;
  const std::uint32_t head = blockIdx.y;
  const std::uint32_t first_query = blockIdx.x * kSlotTile + wave * 16;
  const std::size_t skip = std::size_t{head} * slots * kHeadDim;
  const uint2 window =
      windows != nullptr ? windows[blockIdx.x] : make_uint2(0, slots);

  Half16 query[kDimTiles];
#pragma unroll
  for (std::uint32_t d = 0; d < kDimTiles; ++d)
    query[d] =
        Load16(q + skip + std::size_t{first_query + row} * kHeadDim + d * 16);
  Float8 sums[kDimTiles] = {};
  float top[8];
  float total[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    top[i] = -INFINITY;
    total[i] = 0.0F;
  }
  for (std::uint32_t first = window.x; first < window.y; first += kSlotTile) {
    Float8 scores[kKeyTiles] = {};
    bool live[kKeyTiles];
#pragma unroll
    for (std::uint32_t t = 0; t < kKeyTiles; ++t) {
      const std::uint32_t key = first + t * 16 + row;
      live[t] = order[key] != kNoPatch;
#pragma unroll
      for (std::uint32_t d = 0; d < kDimTiles; ++d)
        scores[t] = Wmma(
            query[d], Load16(k + skip + std::size_t{key} * kHeadDim + d * 16),
            scores[t]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float best = -INFINITY;
#pragma unroll
      for (std::uint32_t t = 0; t < kKeyTiles; ++t)
        best = fmaxf(best, live[t] ? scores[t][i] : -INFINITY);
#pragma unroll
      for (int step = 8; step > 0; step /= 2)
        best = fmaxf(best, __shfl_xor(best, step, 32));
      best = fmaxf(best, top[i]);
      const float keep = __expf(top[i] - best);
      float sum = 0.0F;
#pragma unroll
      for (std::uint32_t t = 0; t < kKeyTiles; ++t) {
        const float weight = live[t] ? __expf(scores[t][i] - best) : 0.0F;
        sum += weight;
        weights[wave][2 * i + upper][t * 16 + row] = __float2half(weight);
      }
#pragma unroll
      for (int step = 8; step > 0; step /= 2)
        sum += __shfl_xor(sum, step, 32);
      total[i] = total[i] * keep + sum;
      top[i] = best;
#pragma unroll
      for (std::uint32_t d = 0; d < kDimTiles; ++d)
        sums[d][i] *= keep;
    }
    WaveFence();
#pragma unroll
    for (std::uint32_t t = 0; t < kKeyTiles; ++t) {
      const Half16 weight = Load16(&weights[wave][row][t * 16]);
#pragma unroll
      for (std::uint32_t d = 0; d < kDimTiles; ++d)
        sums[d] = Wmma(weight,
                       Load16(v + skip + std::size_t{d * 16 + row} * slots +
                              first + t * 16),
                       sums[d]);
    }
    WaveFence();
  }
#pragma unroll
  for (std::uint32_t d = 0; d < kDimTiles; ++d) {
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      const std::size_t slot = first_query + 2 * i + upper;
      half[(slot * heads + head) * kHeadDim + d * 16 + row] =
          Saturated(sums[d][i] / total[i]);
    }
  }
}

__global__ void MergeKernel(const std::uint16_t* patches,
                            const std::uint32_t* slots, std::uint32_t across,
                            std::uint32_t merge, std::uint16_t* half,
                            std::uint32_t first, std::uint32_t count,
                            std::uint32_t width) {
  const std::uint32_t each = merge * merge;
  const std::uint32_t i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= count * width * each)
    return;
  const std::uint32_t token = first + i / (width * each);
  const std::uint32_t column = i % (width * each);
  const std::uint32_t tokens_across = across / merge;
  const std::uint32_t s = column % each;
  const std::uint32_t patch =
      (token / tokens_across * merge + s / merge) * across +
      token % tokens_across * merge + s % merge;
  half[i] = patches[std::size_t{slots[patch]} * width + column / each];
}

__global__ void RmsNormKernel(const float* x, float eps, float* out,
                              std::uint32_t width) {
  __shared__ float scratch[kWaves];
  const std::size_t base = std::size_t{blockIdx.x} * width;
  float sum = 0.0F;
  for (std::uint32_t j = threadIdx.x; j < width; j += kThreads)
    sum += x[base + j] * x[base + j];
  const float scale =
      1.0F / sqrtf(BlockSum(sum, scratch) / static_cast<float>(width) + eps);
  for (std::uint32_t j = threadIdx.x; j < width; j += kThreads)
    out[base + j] = x[base + j] * scale;
}

}  // namespace

void Patchify(const std::uint8_t* pixels, const std::uint32_t* order,
              std::uint16_t* half, std::uint32_t count,
              std::uint32_t patches_across, std::uint32_t patch_size,
              std::uint32_t padded, hipStream_t stream) {
  PatchifyKernel<<<BlocksOf(std::size_t{count} * padded), kThreads, 0,
                   stream>>>(pixels, order, half, count, patches_across,
                             patch_size, padded);
  CheckLaunch("patchify");
}

void Embed(const float* patches, const std::uint32_t* order,
           const PositionTap* taps, const float* table, const float* gain,
           const float* bias, float eps, float* x, std::uint32_t count,
           std::uint32_t width, hipStream_t stream) {
  EmbedKernel<<<count, kThreads, 0, stream>>>(patches, order, taps, table, gain,
                                              bias, eps, x, width);
  CheckLaunch("patch embedding");
}

void LayerNorm(const float* x, const float* gain, const float* bias, float eps,
               std::uint16_t* half, std::uint32_t count, std::uint32_t width,
               hipStream_t stream) {
  LayerNormKernel<<<count, kThreads, 0, stream>>>(x, gain, bias, eps, half,
                                                  width);
  CheckLaunch("vision norm");
}

namespace {
template<Finish kFinish>
void LaunchMultiply(const std::uint16_t* weights, const float* bias,
                    const std::uint16_t* half, void* out, std::uint32_t count,
                    std::uint32_t m, std::uint32_t k, hipStream_t stream) {
  if (count == 0 || m == 0 || k == 0 || m % kGemmTile != 0 ||
      k % kGemmTile != 0)
    throw std::invalid_argument("muse_glimmer: unsupported vision product");
  const dim3 grid((count + kTokens - 1) / kTokens, (m + kRows - 1) / kRows);
  MultiplyKernel<kFinish>
      <<<grid, kThreads, 0, stream>>>(weights, bias, half, out, count, m, k);
  CheckLaunch("vision product");
}
}  // namespace

void Multiply(const std::uint16_t* weights, const std::uint16_t* half,
              float* out, std::uint32_t count, std::uint32_t m, std::uint32_t k,
              hipStream_t stream) {
  LaunchMultiply<Finish::kStore>(weights, nullptr, half, out, count, m, k,
                                 stream);
}

void MultiplyAdd(const std::uint16_t* weights, const float* bias,
                 const std::uint16_t* half, float* x, std::uint32_t count,
                 std::uint32_t m, std::uint32_t k, hipStream_t stream) {
  LaunchMultiply<Finish::kAdd>(weights, bias, half, x, count, m, k, stream);
}

void MultiplyGelu(const std::uint16_t* weights, const float* bias,
                  const std::uint16_t* half, std::uint16_t* out,
                  std::uint32_t count, std::uint32_t m, std::uint32_t k,
                  hipStream_t stream) {
  LaunchMultiply<Finish::kGelu>(weights, bias, half, out, count, m, k, stream);
}

void PlaceQkv(const float* qkv, const float* bias, const std::uint32_t* order,
              const float2* turns, std::uint32_t patches_across,
              const AttentionRows& rows, std::uint32_t first,
              std::uint32_t count, std::uint32_t heads, hipStream_t stream) {
  PlaceQkvKernel<<<dim3(heads, (count + kLanes - 1) / kLanes), 3 * kLanes, 0,
                   stream>>>(qkv, bias, order, turns, patches_across, rows.q,
                             rows.k, rows.v, rows.slots, first, count, heads);
  CheckLaunch("vision heads");
}

void Attend(const AttentionRows& rows, const std::uint32_t* order,
            const uint2* windows, std::uint16_t* half, std::uint32_t heads,
            hipStream_t stream) {
  AttendKernel<<<dim3(rows.slots / kSlotTile, heads), kLanes * kAttendWaves, 0,
                 stream>>>(rows.q, rows.k, rows.v, order, windows, half,
                           rows.slots, heads);
  CheckLaunch("vision attention");
}

void MergePatches(const std::uint16_t* patches, const std::uint32_t* slots,
                  std::uint32_t patches_across, std::uint32_t merge,
                  std::uint16_t* half, std::uint32_t first, std::uint32_t count,
                  std::uint32_t width, hipStream_t stream) {
  MergeKernel<<<BlocksOf(std::size_t{count} * width * merge * merge), kThreads,
                0, stream>>>(patches, slots, patches_across, merge, half, first,
                             count, width);
  CheckLaunch("patch merge");
}

void RmsNorm(const float* x, float eps, float* out, std::uint32_t count,
             std::uint32_t width, hipStream_t stream) {
  RmsNormKernel<<<count, kThreads, 0, stream>>>(x, eps, out, width);
  CheckLaunch("image rows");
}

}  // namespace gufo::models::muse_glimmer::vision
