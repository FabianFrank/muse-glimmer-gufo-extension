#include "hip/draft_layers.hpp"

#include <stdexcept>

#include "hip/attend.hip.hpp"
#include "hip/device.hip.hpp"

namespace gufo::models::muse_glimmer::rocm {
namespace {

__device__ __forceinline__ float Brain(std::uint16_t bits) {
  return __builtin_bit_cast(float, std::uint32_t{bits} << 16);
}

__global__ void AddKernel(float* y, const float* x, std::size_t count) {
  for (std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
       i < count; i += std::size_t{gridDim.x} * blockDim.x)
    y[i] += x[i];
}

__global__ void __launch_bounds__(kThreads)
    ResidualNormKernel(float* x, const float* add, const float* gain, float eps,
                       float* out, std::uint32_t cols) {
  __shared__ float scratch[kWaves];
  const std::size_t at = std::size_t{blockIdx.x} * cols;
  float squares = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < cols; i += kThreads) {
    float value = x[at + i];
    if (add != nullptr) {
      value += add[at + i];
      x[at + i] = value;
    }
    squares = fmaf(value, value, squares);
  }
  const float scale = 1.0F / sqrtf(BlockSum(squares, scratch) / cols + eps);
  for (std::uint32_t i = threadIdx.x; i < cols; i += kThreads)
    out[at + i] = x[at + i] * scale * gain[i];
}

constexpr std::uint32_t kBrainRows = 16;

/// One wave per matrix row and kBrainRows input rows; a lane takes two
/// consecutive columns of every 64.
__global__ void __launch_bounds__(kThreads)
    BrainKernel(const std::uint32_t* __restrict__ matrix, std::uint32_t m,
                const float* __restrict__ x, float* __restrict__ y,
                std::uint32_t rows, std::uint32_t cols) {
  const std::uint32_t job = blockIdx.x * kWaves + threadIdx.x / kLanes;
  const std::uint32_t row = job % m;
  const std::uint32_t first = job / m * kBrainRows;
  if (first >= rows)
    return;
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t count = min(rows - first, kBrainRows);
  matrix += std::size_t{row} * (cols / 2);
  x += std::size_t{first} * cols;
  float total[kBrainRows] = {};
  for (std::uint32_t pair = lane; pair < cols / 2; pair += kLanes) {
    const std::uint32_t both = matrix[pair];
    const float low = __builtin_bit_cast(float, both << 16);
    const float high = __builtin_bit_cast(float, both & 0xFFFF0000U);
#pragma unroll
    for (std::uint32_t t = 0; t < kBrainRows; ++t) {
      if (t < count) {
        const auto* in = reinterpret_cast<const float2*>(
            x + std::size_t{t} * cols + std::size_t{2} * pair);
        const float2 two = *in;
        total[t] = fmaf(two.x, low, fmaf(two.y, high, total[t]));
      }
    }
  }
#pragma unroll
  for (std::uint32_t t = 0; t < kBrainRows; ++t) {
    const float sum = WaveSum(total[t]);
    if (lane == 0 && t < count)
      y[std::size_t{first + t} * m + row] = sum;
  }
}

__global__ void __launch_bounds__(kThreads)
    ConvolveKernel(DeviceConv conv, std::uint32_t side, const float* dynamic,
                   const float* x, float* y, std::uint32_t cols) {
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t groups = cols / kConvGroup;
  const std::uint16_t* base = conv.base + std::size_t{side} * kConvTaps * cols;
  dynamic += (std::size_t{row} * 2 + side) * kConvTaps * groups;
  x += std::size_t{row} * cols;
  y += std::size_t{row} * cols;
  const bool first = row % kDraftBlock == 0;
  for (std::uint32_t i = threadIdx.x; i < cols; i += kThreads) {
    const std::uint32_t group = i / kConvGroup;
    float value = (dynamic[group] + Brain(base[i])) * x[i];
    if (!first)
      value += (dynamic[groups + group] + Brain(base[cols + i])) *
               x[static_cast<std::ptrdiff_t>(i) - cols];
    y[i] = value;
  }
}

/// Task (kv head, quarter of the block): 16 queries of four rows.
__global__ void __launch_bounds__(kThreads)
    BlockAttentionKernel(BlockAttentionArgs a) {
  constexpr std::uint32_t kRows = 16 / kDraftShare;
  constexpr std::uint32_t kParts = kDraftBlock / kRows;
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t sub = lane % 16;
  const std::uint32_t task = blockIdx.x * kWaves + threadIdx.x / kLanes;
  const std::uint32_t kv = task / kParts;
  if (kv >= a.kv_heads)
    return;
  const std::uint32_t row = task % kParts * kRows + sub / kDraftShare;
  const std::size_t at =
      ((std::size_t{row} * a.kv_heads + kv) * kDraftShare + sub % kDraftShare) *
      kHeadDim;
  const std::uint32_t from =
      a.position + 1 > a.window ? a.position + 1 - a.window : 0;
  const State st =
      Attend(a.cache, a.kv_heads, a.q + at, kv, from, a.position + kDraftBlock);
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
#pragma unroll
    for (std::uint32_t l = 0; l < 8; ++l)
      a.out[at + d * 16 + 2 * l + lane / 16] = st.values[d][l] / st.sum;
  }
}

__global__ void __launch_bounds__(kThreads)
    CandidateKernel(const float* logits, std::int32_t* best,
                    std::uint32_t cols) {
  // Every thread's best kCandidates, then rounds of taking the best of all.
  __shared__ float tops[kThreads];
  __shared__ std::uint32_t indices[kThreads];
  const std::uint32_t id = threadIdx.x;
  logits += std::size_t{blockIdx.x} * cols;
  best += std::size_t{blockIdx.x} * kCandidates;
  float value[kCandidates];
  std::uint32_t index[kCandidates];
#pragma unroll
  for (std::uint32_t c = 0; c < kCandidates; ++c) {
    value[c] = -INFINITY;
    index[c] = 0xFFFFFFFFU;
  }
  for (std::uint32_t i = id; i < cols; i += kThreads) {
    float v = logits[i];
    if (!(v > value[kCandidates - 1]))
      continue;
    std::uint32_t at = i;
#pragma unroll
    for (std::uint32_t c = 0; c < kCandidates; ++c) {
      if (v > value[c]) {
        const float other = value[c];
        const std::uint32_t other_at = index[c];
        value[c] = v;
        index[c] = at;
        v = other;
        at = other_at;
      }
    }
  }
  std::uint32_t used = 0;
  for (std::uint32_t round = 0; round < kCandidates; ++round) {
    tops[id] = used < kCandidates ? value[used] : -INFINITY;
    indices[id] = used < kCandidates ? index[used] : 0xFFFFFFFFU;
    __syncthreads();
    for (std::uint32_t step = kThreads / 2; step > 0; step /= 2) {
      if (id < step) {
        const float other = tops[id + step];
        const std::uint32_t other_index = indices[id + step];
        if (other > tops[id] ||
            (other == tops[id] && other_index < indices[id])) {
          tops[id] = other;
          indices[id] = other_index;
        }
      }
      __syncthreads();
    }
    const std::uint32_t winner = indices[0];
    if (id == 0)
      best[round] = static_cast<std::int32_t>(winner < cols ? winner : 0);
    if (used < kCandidates && index[used] == winner)
      ++used;
    __syncthreads();
  }
}

/// Thread (previous, next).
__global__ void __launch_bounds__(kThreads) ScoreKernel(SelectorArgs a) {
  static_assert(kThreads == kCandidates * kCandidates);
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t previous = threadIdx.x / kCandidates;
  const std::uint32_t next = threadIdx.x % kCandidates;
  const std::uint32_t in_block = row % (kDraftBlock - 1);
  const std::size_t before =
      in_block == 0
          ? a.anchors[row / (kDraftBlock - 1)]
          : a.candidates[std::size_t{row - 1} * kCandidates + previous];
  const std::size_t token = a.candidates[std::size_t{row} * kCandidates + next];
  const std::uint16_t* from = a.predecessor + before * a.rank;
  const std::uint16_t* to = a.successor + token * a.rank;
  const float* condition = a.condition + std::size_t{row} * a.rank;
  float score = a.logits[std::size_t{row} * a.vocab + token];
  for (std::uint32_t r = 0; r < a.rank; ++r)
    score = fmaf(condition[r] * Brain(from[r]), Brain(to[r]), score);
  a.scores[std::size_t{row} * kThreads + threadIdx.x] = score;
}

}  // namespace

void AddRows(float* y, const float* x, std::size_t count, hipStream_t stream) {
  const std::size_t blocks = (count + kThreads - 1) / kThreads;
  AddKernel<<<static_cast<std::uint32_t>(blocks < 1024 ? blocks : 1024),
              kThreads, 0, stream>>>(y, x, count);
  CheckLaunch("AddRows");
}

void ResidualNorm(float* x, const float* add, const float* gain, float eps,
                  float* out, std::uint32_t rows, std::uint32_t cols,
                  hipStream_t stream) {
  ResidualNormKernel<<<rows, kThreads, 0, stream>>>(x, add, gain, eps, out,
                                                    cols);
  CheckLaunch("ResidualNorm");
}

void MultiplyBrain(const std::uint16_t* matrix, std::uint32_t m, const float* x,
                   float* y, std::uint32_t rows, std::uint32_t cols,
                   hipStream_t stream) {
  if (cols % 2 != 0)
    throw std::invalid_argument("MultiplyBrain: odd width");
  const std::uint32_t jobs = (rows + kBrainRows - 1) / kBrainRows * m;
  BrainKernel<<<(jobs + kWaves - 1) / kWaves, kThreads, 0, stream>>>(
      reinterpret_cast<const std::uint32_t*>(matrix), m, x, y, rows, cols);
  CheckLaunch("MultiplyBrain");
}

void Convolve(const DeviceConv& conv, std::uint32_t side, const float* dynamic,
              const float* x, float* y, std::uint32_t rows, std::uint32_t cols,
              hipStream_t stream) {
  ConvolveKernel<<<rows, kThreads, 0, stream>>>(conv, side, dynamic, x, y,
                                                cols);
  CheckLaunch("Convolve");
}

void BlockAttention(const BlockAttentionArgs& args, hipStream_t stream) {
  const std::uint32_t tasks = args.kv_heads * kDraftBlock * kDraftShare / 16;
  BlockAttentionKernel<<<(tasks + kWaves - 1) / kWaves, kThreads, 0, stream>>>(
      args);
  CheckLaunch("BlockAttention");
}

void TopCandidates(const float* logits, std::int32_t* best, std::uint32_t rows,
                   std::uint32_t cols, hipStream_t stream) {
  CandidateKernel<<<rows, kThreads, 0, stream>>>(logits, best, cols);
  CheckLaunch("TopCandidates");
}

void ScoreCandidates(const SelectorArgs& args, std::uint32_t rows,
                     hipStream_t stream) {
  ScoreKernel<<<rows, kThreads, 0, stream>>>(args);
  CheckLaunch("ScoreCandidates");
}

}  // namespace gufo::models::muse_glimmer::rocm
