#include "hip/ggml_gemv.hpp"

#include <algorithm>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <mutex>
#include <stdexcept>

#include "hip/device.hip.hpp"
#include "hip/layers.hpp"

// Products of GGML-quantized weights with FP32 activations.
//
// Weights for ProjectGgml are in GroupRows order (kRowGroup = 128 rows,
// 256-column super-blocks stored contiguously). Up to kMaxGemvRows (16)
// activation rows use one FP16-WMMA pass over the weights (GemvWmmaKernel),
// bit-identical across batch sizes 1..16. Longer batches use a 128x128 tiled
// FP16-WMMA prefill GEMM (GemmKernel). Same-format projections passed together
// are fused into one kernel launch.
namespace gufo::models::muse_glimmer::rocm {
namespace {

__constant__ std::int8_t kIq4Values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
__constant__ std::uint32_t kIq3sGridDev[512];

void EnsureIq3sGrid() {
  static std::once_flag once;
  std::call_once(once, [] {
    const hipError_t status =
        hipMemcpyToSymbol(HIP_SYMBOL(kIq3sGridDev), quant::Iq3sGrid(),
                          512 * sizeof(std::uint32_t));
    if (status != hipSuccess)
      throw std::runtime_error(std::string("IQ3_S grid upload: ") +
                               hipGetErrorString(status));
  });
}

using Half16 = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using Float8 = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ std::uint16_t Load16(const std::uint8_t* at) {
  return static_cast<std::uint16_t>(at[0] | (at[1] << 8));
}

__device__ __forceinline__ std::uint32_t Load32(const std::uint8_t* at) {
  std::uint32_t v;
  __builtin_memcpy(&v, at, 4);
  return v;
}

__device__ __forceinline__ _Float16 ToHalf(float value) {
  return __builtin_bit_cast(_Float16, SaturateToHalf(value));
}

__device__ __forceinline__ std::uint32_t Pack2Half(float a, float b) {
  const std::uint16_t ha = __builtin_bit_cast(std::uint16_t, SaturateToHalf(a));
  const std::uint16_t hb = __builtin_bit_cast(std::uint16_t, SaturateToHalf(b));
  return std::uint32_t{ha} | (std::uint32_t{hb} << 16U);
}

__device__ __forceinline__ Half16 LoadHalf16(const _Float16* at) {
  uint4 words[2] = {reinterpret_cast<const uint4*>(at)[0],
                    reinterpret_cast<const uint4*>(at)[1]};
  Half16 out;
  __builtin_memcpy(&out, words, sizeof(out));
  return out;
}

/// The scale and minimum of sub-block `s` of a Q4_K or Q5_K block.
__device__ __forceinline__ void ScaleMin(const std::uint8_t* scales,
                                         std::uint32_t s, float* scale,
                                         float* min) {
  std::uint32_t sc, m;
  if (s < 4) {
    sc = scales[s] & 63U;
    m = scales[s + 4] & 63U;
  } else {
    sc = (scales[s + 4] & 0xFU) | ((scales[s - 4] >> 6U) << 4U);
    m = (scales[s + 4] >> 4U) | ((scales[s] >> 6U) << 4U);
  }
  *scale = static_cast<float>(sc);
  *min = static_cast<float>(m);
}

/// Values `at .. at + 7` inside one 256-element super-block `b` (`at` a
/// multiple of 8, 0..248), as ggml dequantizes them.
template<GgmlKind K>
__device__ __forceinline__ void Decode8Block(const std::uint8_t* b,
                                             std::uint32_t at,
                                             float (&out)[8]) {
  if constexpr (K == GgmlKind::kF32) {
    const float4 a = *reinterpret_cast<const float4*>(b + 4 * at);
    const float4 c = *reinterpret_cast<const float4*>(b + 4 * at + 16);
    out[0] = a.x, out[1] = a.y, out[2] = a.z, out[3] = a.w;
    out[4] = c.x, out[5] = c.y, out[6] = c.z, out[7] = c.w;
  } else if constexpr (K == GgmlKind::kF16) {
    const uint4 v = *reinterpret_cast<const uint4*>(b + 2 * at);
    const std::uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 8; ++i)
      out[i] = Half(static_cast<std::uint16_t>(words[i / 2] >> (16 * (i % 2))));
  } else if constexpr (K == GgmlKind::kBF16) {
    const uint4 v = *reinterpret_cast<const uint4*>(b + 2 * at);
    const std::uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 8; ++i)
      out[i] = __uint_as_float((words[i / 2] >> (16 * (i % 2))) << 16U);
  } else if constexpr (K == GgmlKind::kQ8_0) {
    const std::uint8_t* sb = b + (at / 32) * 34;
    const float d = Half(Load16(sb));
    const auto* q = reinterpret_cast<const std::int8_t*>(sb + 2 + at % 32);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      out[i] = d * static_cast<float>(q[i]);
  } else if constexpr (K == GgmlKind::kQ4_0 || K == GgmlKind::kIQ4_NL) {
    const std::uint8_t* sb = b + (at / 32) * 18;
    const float d = Half(Load16(sb));
    const std::uint32_t o = at % 32;
    const std::uint8_t* q = sb + 2 + (o % 16);
    const std::uint32_t shift = o < 16 ? 0 : 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const std::uint32_t nibble = (q[i] >> shift) & 0xFU;
      out[i] = K == GgmlKind::kQ4_0
                   ? d * static_cast<float>(static_cast<int>(nibble) - 8)
                   : d * static_cast<float>(kIq4Values[nibble]);
    }
  } else if constexpr (K == GgmlKind::kQ4_K || K == GgmlKind::kQ5_K) {
    const std::uint32_t group = at / 64;
    const std::uint32_t half = at % 64 / 32;
    const std::uint32_t inside = at % 32;
    const std::uint32_t sub = 2 * group + half;
    const float d = Half(Load16(b));
    const float dmin = Half(Load16(b + 2));
    float sc, m;
    ScaleMin(b + 4, sub, &sc, &m);
    const float scale = d * sc;
    const float min = dmin * m;
    const std::uint8_t* qs =
        b + (K == GgmlKind::kQ4_K ? 16 : 48) + 32 * group + inside;
    const std::uint32_t qw0 = Load32(qs);
    const std::uint32_t qw1 = Load32(qs + 4);
    const std::uint32_t shift = 4 * half;
    if constexpr (K == GgmlKind::kQ4_K) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out[i] = fmaf(
            scale, static_cast<float>((qw0 >> (8 * i + shift)) & 0xFU), -min);
        out[4 + i] = fmaf(
            scale, static_cast<float>((qw1 >> (8 * i + shift)) & 0xFU), -min);
      }
    } else {
      const std::uint8_t* qh = b + 16 + inside;
      const std::uint32_t hw0 = Load32(qh);
      const std::uint32_t hw1 = Load32(qh + 4);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const std::uint32_t q0 = ((qw0 >> (8 * i + shift)) & 0xFU) |
                                 ((((hw0 >> (8 * i)) >> sub) & 1U) << 4U);
        const std::uint32_t q1 = ((qw1 >> (8 * i + shift)) & 0xFU) |
                                 ((((hw1 >> (8 * i)) >> sub) & 1U) << 4U);
        out[i] = fmaf(scale, static_cast<float>(q0), -min);
        out[4 + i] = fmaf(scale, static_cast<float>(q1), -min);
      }
    }
  } else if constexpr (K == GgmlKind::kQ6_K) {
    const std::uint32_t n = at / 128;
    const std::uint32_t quarter = at % 128 / 32;
    const std::uint32_t l = at % 32;
    const std::uint8_t* ql = b + 64 * n + (quarter % 2) * 32 + l;
    const std::uint8_t* qh = b + 128 + 32 * n + l;
    const auto* scales = reinterpret_cast<const std::int8_t*>(b + 192);
    const float d = Half(Load16(b + 208));
    const float scale =
        d * static_cast<float>(scales[8 * n + 2 * quarter + l / 16]);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const std::uint32_t low = quarter < 2 ? ql[i] & 0xFU : ql[i] >> 4U;
      const std::uint32_t high = (qh[i] >> (2 * quarter)) & 3U;
      out[i] =
          scale * static_cast<float>(static_cast<int>(low | high << 4U) - 32);
    }
  } else if constexpr (K == GgmlKind::kIQ3_S) {
    const std::uint32_t ib32 = at / 32;
    const std::uint32_t l = (at % 32) / 8;
    const std::uint32_t qh = b[66 + ib32];
    const std::uint32_t qs0 = b[2 + ib32 * 8 + 2 * l];
    const std::uint32_t qs1 = b[2 + ib32 * 8 + 2 * l + 1];
    const std::uint32_t g0 = kIq3sGridDev[qs0 | ((qh << (8 - 2 * l)) & 256U)];
    const std::uint32_t g1 = kIq3sGridDev[qs1 | ((qh << (7 - 2 * l)) & 256U)];
    const std::uint32_t signs = b[74 + ib32 * 4 + l];
    const std::uint32_t sbyte = b[106 + ib32 / 2];
    const std::uint32_t sn = (ib32 % 2 == 0) ? (sbyte & 0xFU) : (sbyte >> 4U);
    const float db = Half(Load16(b)) * static_cast<float>(1 + 2 * sn);
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      const float m0 = static_cast<float>((g0 >> (8 * jj)) & 0xFFU);
      const float m1 = static_cast<float>((g1 >> (8 * jj)) & 0xFFU);
      out[jj] = ((signs >> jj) & 1U) ? -db * m0 : db * m0;
      out[4 + jj] = ((signs >> (4 + jj)) & 1U) ? -db * m1 : db * m1;
    }
  } else {  // kIQ4_XS
    const std::uint32_t ib = at / 32;
    const std::uint32_t j = at % 32;
    const float d = Half(Load16(b));
    const std::uint32_t scales_h = Load16(b + 2);
    const std::uint32_t low = (b[4 + ib / 2] >> (4 * (ib % 2))) & 0xFU;
    const std::uint32_t level = low | (((scales_h >> (2 * ib)) & 3U) << 4U);
    const float dl = d * static_cast<float>(static_cast<int>(level) - 32);
    const std::uint8_t* q = b + 8 + 16 * ib + (j % 16);
    const std::uint32_t shift = j < 16 ? 0 : 4;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      out[i] = dl * static_cast<float>(kIq4Values[(q[i] >> shift) & 0xFU]);
  }
}

struct GgmlParts {
  struct Part {
    const std::uint8_t* data;
    float* y;
    std::uint32_t rows;
  };
  Part at[kMaxProjections];
  std::uint32_t count;
};

struct GgmlGroup {
  const std::uint8_t* base;
  float* y;
  std::uint32_t m;
  std::uint32_t first_row;
  std::uint32_t tall;
};

__device__ __forceinline__ GgmlGroup FindGgmlGroup(const GgmlParts& parts,
                                                   std::uint32_t block_m,
                                                   std::uint32_t groups,
                                                   std::size_t unit_bytes) {
  for (std::uint32_t p = 0; p < parts.count; ++p) {
    const std::uint32_t blocks = (parts.at[p].rows + kRowGroup - 1) / kRowGroup;
    if (block_m < blocks) {
      const std::uint32_t first = block_m * kRowGroup;
      const std::uint32_t tall = min(kRowGroup, parts.at[p].rows - first);
      return {
          .base = parts.at[p].data + std::size_t{first} * groups * unit_bytes,
          .y = parts.at[p].y,
          .m = parts.at[p].rows,
          .first_row = first,
          .tall = tall};
    }
    block_m -= blocks;
  }
  return {};
}

constexpr std::size_t GgmlUnitBytes(GgmlKind kind) {
  switch (kind) {
    case GgmlKind::kF32:
      return 256 * 4;
    case GgmlKind::kF16:
    case GgmlKind::kBF16:
      return 256 * 2;
    case GgmlKind::kQ4_0:
    case GgmlKind::kIQ4_NL:
      return 8 * 18;
    case GgmlKind::kQ8_0:
      return 8 * 34;
    case GgmlKind::kIQ3_S:
      return 110;
    case GgmlKind::kQ4_K:
      return 144;
    case GgmlKind::kQ5_K:
      return 176;
    case GgmlKind::kQ6_K:
      return 210;
    case GgmlKind::kIQ4_XS:
      return 136;
  }
  return 0;
}

/// Unified small-batch WMMA kernel (1..kMaxGemvRows activation rows).
/// One block computes kRowGroup (128) weight rows across 8 waves (16 rows per
/// wave) x 16 activation rows. For quantized formats, each wave stages its 16
/// contiguous GroupRows blocks into wave-local LDS via coalesced 32-bit loads
/// before decoding, eliminating uncoalesced byte-level global reads.
template<GgmlKind K>
__global__ void __launch_bounds__(kThreads)
    GemvWmmaKernel(GgmlParts parts, std::size_t unit_bytes,
                   const float* __restrict__ x, std::uint32_t cols,
                   std::uint32_t rows) {
  constexpr std::uint32_t kTile = 16;
  constexpr std::uint32_t kStride =
      kGroup + 8;  // 264 halves, bank-conflict free
  constexpr std::size_t kUnit = GgmlUnitBytes(K);
  constexpr bool kStageBlocks = (kUnit <= 272);
  constexpr std::size_t kWaveWords = kStageBlocks ? (kTile * kUnit + 3) / 4 : 1;
  __shared__ _Float16 s_x[kTile][kStride];
  __shared__ std::uint32_t s_w[kWaves][kWaveWords];

  const std::uint32_t groups = cols / kGroup;
  const GgmlGroup grp = FindGgmlGroup(parts, blockIdx.x, groups, unit_bytes);
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t wave = tid / kLanes;
  const std::uint32_t lane = tid % kLanes;
  const std::uint32_t sub = lane % kTile;
  const std::uint32_t half = lane / kTile;
  const std::uint32_t w_base = wave * kTile;
  const std::uint32_t w_local = w_base + sub;
  const std::uint32_t wave_rows =
      w_base < grp.tall ? min(kTile, grp.tall - w_base) : 0;
  const bool live = w_local < grp.tall;

  // Zero inactive activation rows once; active rows are overwritten per group.
  for (std::uint32_t r = rows; r < kTile; ++r)
    s_x[r][tid] = _Float16(0.0F);

  Float8 acc{0, 0, 0, 0, 0, 0, 0, 0};

  for (std::uint32_t g = 0; g < groups; ++g) {
    for (std::uint32_t r = 0; r < rows; ++r)
      s_x[r][tid] = ToHalf(x[std::size_t{r} * cols + g * kGroup + tid]);
    __syncthreads();

    const std::uint8_t* blk = nullptr;
    if constexpr (kStageBlocks) {
      if (wave_rows > 0) {
        const std::uint8_t* const src =
            grp.base + (std::size_t{g} * grp.tall + w_base) * kUnit;
        const std::size_t bytes = std::size_t{wave_rows} * kUnit;
        const std::size_t words = bytes / 4;
        const auto* const src32 = reinterpret_cast<const std::uint32_t*>(src);
        std::uint32_t* const dst32 = s_w[wave];
        for (std::size_t wi = lane; wi < words; wi += kLanes)
          dst32[wi] = src32[wi];
        if ((bytes & 2U) != 0 && lane == 0) {
          reinterpret_cast<std::uint16_t*>(dst32)[words * 2] =
              *reinterpret_cast<const std::uint16_t*>(src + words * 4);
        }
        __builtin_amdgcn_wave_barrier();
        if (live)
          blk = reinterpret_cast<const std::uint8_t*>(dst32) + sub * kUnit;
      }
    } else if (live) {
      blk = grp.base + (std::size_t{g} * grp.tall + w_local) * kUnit;
    }

#pragma unroll 4
    for (std::uint32_t ks = 0; ks < 16; ++ks) {
      std::uint32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
      if (live) {
        float vals[8];
        Decode8Block<K>(blk, ks * 16 + half * 8, vals);
        h0 = Pack2Half(vals[0], vals[1]);
        h1 = Pack2Half(vals[2], vals[3]);
        h2 = Pack2Half(vals[4], vals[5]);
        h3 = Pack2Half(vals[6], vals[7]);
      }
      const std::uint32_t o0 = __shfl_xor(h0, 16, 32);
      const std::uint32_t o1 = __shfl_xor(h1, 16, 32);
      const std::uint32_t o2 = __shfl_xor(h2, 16, 32);
      const std::uint32_t o3 = __shfl_xor(h3, 16, 32);
      std::uint32_t words[8];
      if (half == 0) {
        words[0] = h0, words[1] = h1, words[2] = h2, words[3] = h3;
        words[4] = o0, words[5] = o1, words[6] = o2, words[7] = o3;
      } else {
        words[0] = o0, words[1] = o1, words[2] = o2, words[3] = o3;
        words[4] = h0, words[5] = h1, words[6] = h2, words[7] = h3;
      }
      Half16 a;
      __builtin_memcpy(&a, words, sizeof(a));
      const Half16 b = LoadHalf16(&s_x[sub][ks * 16]);
      acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
    }
    __syncthreads();
  }

  if (sub < rows) {
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      const std::uint32_t r = wave * kTile + 2 * i + half;
      if (r < grp.tall)
        grp.y[std::size_t{sub} * grp.m + grp.first_row + r] = acc[i];
    }
  }
}

/// Tiled FP16 WMMA prefill GEMM: y[rows][m] = x[rows][cols] * W[m][cols]^T.
/// One block computes a 128 (M = kRowGroup) x 128 (N) tile; 8 waves arranged
/// 4 (M) x 2 (N), each holding 2 x 4 = 8 FP32 16x16 accumulators.
template<GgmlKind K>
__global__ void __launch_bounds__(kThreads)
    GemmKernel(GgmlParts parts, std::size_t unit_bytes,
               const float* __restrict__ x, std::uint32_t cols,
               std::uint32_t rows) {
  constexpr std::uint32_t kBm = kRowGroup;  // 128
  constexpr std::uint32_t kBn = 128;
  constexpr std::uint32_t kBk = 32;
  constexpr std::uint32_t kStride = kBk + 8;
  __shared__ _Float16 s_w[kBm][kStride];
  __shared__ _Float16 s_x[kBn][kStride];

  const std::uint32_t groups = cols / kGroup;
  const GgmlGroup grp = FindGgmlGroup(parts, blockIdx.x, groups, unit_bytes);
  const std::uint32_t n0 = blockIdx.y * kBn;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t wave = tid / kLanes;
  const std::uint32_t lane = tid % kLanes;
  const std::uint32_t wm = wave / 2;  // 0..3 -> 32 M rows (2 tiles)
  const std::uint32_t wn = wave % 2;  // 0..1 -> 64 N tokens (4 tiles)
  const std::uint32_t sub = lane % 16;
  const std::uint32_t half = lane / 16;

  // 256 threads load 128x32 weights (2 x 8 each) and 128x32 activations.
  const std::uint32_t load_row = tid / 4;        // 0..63
  const std::uint32_t load_col = (tid % 4) * 8;  // 0, 8, 16, 24

  Float8 acc[2][4];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc[i][j] = Float8{0, 0, 0, 0, 0, 0, 0, 0};
  }

  for (std::uint32_t k0 = 0; k0 < cols; k0 += kBk) {
    const std::uint32_t g = k0 / kGroup;
    const std::uint32_t at = (k0 % kGroup) + load_col;
    const std::uint8_t* const g_base =
        grp.base + std::size_t{g} * grp.tall * unit_bytes;
#pragma unroll
    for (std::uint32_t p = 0; p < 2; ++p) {
      const std::uint32_t wr = load_row + p * 64;
      if (wr < grp.tall) {
        float vals[8];
        Decode8Block<K>(g_base + std::size_t{wr} * unit_bytes, at, vals);
#pragma unroll
        for (int i = 0; i < 8; ++i)
          s_w[wr][load_col + i] = ToHalf(vals[i]);
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          s_w[wr][load_col + i] = _Float16(0.0F);
      }

      const std::uint32_t n = n0 + wr;
      if (n < rows) {
        const float* const xp = x + std::size_t{n} * cols + k0 + load_col;
        const float4 a = *reinterpret_cast<const float4*>(xp);
        const float4 b = *reinterpret_cast<const float4*>(xp + 4);
        s_x[wr][load_col + 0] = ToHalf(a.x);
        s_x[wr][load_col + 1] = ToHalf(a.y);
        s_x[wr][load_col + 2] = ToHalf(a.z);
        s_x[wr][load_col + 3] = ToHalf(a.w);
        s_x[wr][load_col + 4] = ToHalf(b.x);
        s_x[wr][load_col + 5] = ToHalf(b.y);
        s_x[wr][load_col + 6] = ToHalf(b.z);
        s_x[wr][load_col + 7] = ToHalf(b.w);
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          s_x[wr][load_col + i] = _Float16(0.0F);
      }
    }
    __syncthreads();

#pragma unroll
    for (std::uint32_t ks = 0; ks < 2; ++ks) {
      const Half16 a0 = LoadHalf16(&s_w[wm * 32 + sub][ks * 16]);
      const Half16 a1 = LoadHalf16(&s_w[wm * 32 + 16 + sub][ks * 16]);
#pragma unroll
      for (std::uint32_t j = 0; j < 4; ++j) {
        const Half16 b = LoadHalf16(&s_x[wn * 64 + j * 16 + sub][ks * 16]);
        acc[0][j] =
            __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc[0][j]);
        acc[1][j] =
            __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc[1][j]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (std::uint32_t j = 0; j < 4; ++j) {
    const std::uint32_t n = n0 + wn * 64 + j * 16 + sub;
    if (n < rows) {
#pragma unroll
      for (std::uint32_t mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          const std::uint32_t r = wm * 32 + mi * 16 + 2 * i + half;
          if (r < grp.tall)
            grp.y[std::size_t{n} * grp.m + grp.first_row + r] = acc[mi][j][i];
        }
      }
    }
  }
}

template<GgmlKind K>
void RunParts(const GgmlParts& parts, std::uint32_t total_blocks,
              const float* x, std::uint32_t cols, std::uint32_t rows,
              hipStream_t stream) {
  const std::size_t unit_bytes = GgmlRowBytes(K, kGroup);
  if (rows <= kMaxGemvRows) {
    GemvWmmaKernel<K><<<total_blocks, kThreads, 0, stream>>>(parts, unit_bytes,
                                                             x, cols, rows);
  } else {
    const dim3 grid(total_blocks, (rows + 127) / 128);
    GemmKernel<K>
        <<<grid, kThreads, 0, stream>>>(parts, unit_bytes, x, cols, rows);
  }
  CheckLaunch("ProjectGgml");
}

/// One block per token; `table` is in file (row-major) order.
template<GgmlKind K>
__global__ void __launch_bounds__(kThreads)
    EmbedKernel(const std::uint8_t* __restrict__ table, std::size_t row_bytes,
                std::size_t unit_bytes, const std::int32_t* __restrict__ tokens,
                float* x, std::uint32_t cols, float eps, bool normalize) {
  __shared__ float scratch[kWaves];
  const std::uint8_t* const row =
      table + static_cast<std::size_t>(tokens[blockIdx.x]) * row_bytes;
  float* const out = x + std::size_t{blockIdx.x} * cols;
  float squares = 0.0F;
  for (std::uint32_t at = threadIdx.x * 8; at < cols; at += kThreads * 8) {
    float values[8];
    Decode8Block<K>(row + (at / kGroup) * unit_bytes, at % kGroup, values);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      out[at + i] = values[i];
      squares = fmaf(values[i], values[i], squares);
    }
  }
  const float scale =
      normalize ? 1.0F / sqrtf(BlockSum(squares, scratch) / cols + eps) : 1.0F;
  if (!normalize)
    return;
  for (std::uint32_t at = threadIdx.x * 8; at < cols; at += kThreads * 8) {
#pragma unroll
    for (int i = 0; i < 8; ++i)
      out[at + i] *= scale;
  }
}

template<GgmlKind K>
void Embed(const DeviceGgml& t, const std::int32_t* tokens, float* x,
           std::uint32_t rows, float eps, hipStream_t stream, bool normalize) {
  EmbedKernel<K><<<rows, kThreads, 0, stream>>>(t.data, GgmlRowBytes(K, t.cols),
                                                GgmlRowBytes(K, kGroup), tokens,
                                                x, t.cols, eps, normalize);
  CheckLaunch("EmbedGgml");
}

}  // namespace

std::size_t GgmlRowBytes(GgmlKind kind, std::uint32_t cols) {
  switch (kind) {
    case GgmlKind::kF32:
      return std::size_t{cols} * 4;
    case GgmlKind::kF16:
    case GgmlKind::kBF16:
      return std::size_t{cols} * 2;
    case GgmlKind::kQ4_0:
    case GgmlKind::kIQ4_NL:
      return std::size_t{cols} / 32 * 18;
    case GgmlKind::kQ8_0:
      return std::size_t{cols} / 32 * 34;
    case GgmlKind::kIQ3_S:
      return std::size_t{cols} / 256 * 110;
    case GgmlKind::kQ4_K:
      return std::size_t{cols} / 256 * 144;
    case GgmlKind::kQ5_K:
      return std::size_t{cols} / 256 * 176;
    case GgmlKind::kQ6_K:
      return std::size_t{cols} / 256 * 210;
    case GgmlKind::kIQ4_XS:
      return std::size_t{cols} / 256 * 136;
  }
  return 0;
}

#define MUSE_GGML_DISPATCH(CALL, ...)       \
  switch (CALL##_kind) {                    \
    case GgmlKind::kF32:                    \
      CALL<GgmlKind::kF32>(__VA_ARGS__);    \
      return;                               \
    case GgmlKind::kF16:                    \
      CALL<GgmlKind::kF16>(__VA_ARGS__);    \
      return;                               \
    case GgmlKind::kBF16:                   \
      CALL<GgmlKind::kBF16>(__VA_ARGS__);   \
      return;                               \
    case GgmlKind::kQ4_0:                   \
      CALL<GgmlKind::kQ4_0>(__VA_ARGS__);   \
      return;                               \
    case GgmlKind::kQ8_0:                   \
      CALL<GgmlKind::kQ8_0>(__VA_ARGS__);   \
      return;                               \
    case GgmlKind::kIQ4_NL:                 \
      CALL<GgmlKind::kIQ4_NL>(__VA_ARGS__); \
      return;                               \
    case GgmlKind::kIQ3_S:                  \
      EnsureIq3sGrid();                     \
      CALL<GgmlKind::kIQ3_S>(__VA_ARGS__);  \
      return;                               \
    case GgmlKind::kQ4_K:                   \
      CALL<GgmlKind::kQ4_K>(__VA_ARGS__);   \
      return;                               \
    case GgmlKind::kQ5_K:                   \
      CALL<GgmlKind::kQ5_K>(__VA_ARGS__);   \
      return;                               \
    case GgmlKind::kQ6_K:                   \
      CALL<GgmlKind::kQ6_K>(__VA_ARGS__);   \
      return;                               \
    case GgmlKind::kIQ4_XS:                 \
      CALL<GgmlKind::kIQ4_XS>(__VA_ARGS__); \
      return;                               \
  }                                         \
  throw std::invalid_argument("muse_glimmer: unsupported GGML type")

void DispatchParts(GgmlKind RunParts_kind, const GgmlParts& parts,
                   std::uint32_t total_blocks, const float* x,
                   std::uint32_t cols, std::uint32_t rows, hipStream_t stream) {
  MUSE_GGML_DISPATCH(RunParts, parts, total_blocks, x, cols, rows, stream);
}

void ProjectGgml(std::span<const GgmlProjection> projections, const float* x,
                 std::uint32_t rows, hipStream_t stream) {
  if (projections.empty() || projections.size() > kMaxProjections || rows == 0)
    throw std::invalid_argument("muse_glimmer: unsupported GGML projection");
  const std::uint32_t cols = projections[0].w.cols;
  if (cols % kGroup != 0)
    throw std::invalid_argument("muse_glimmer: unsupported GGML projection");
  for (const auto& p : projections) {
    if (p.w.cols != cols)
      throw std::invalid_argument("muse_glimmer: mismatched projection width");
  }
  bool done[kMaxProjections] = {};
  for (std::size_t i = 0; i < projections.size(); ++i) {
    if (done[i])
      continue;
    const GgmlKind kind = projections[i].w.kind;
    GgmlParts parts{};
    std::uint32_t total_blocks = 0;
    for (std::size_t j = i; j < projections.size(); ++j) {
      if (done[j] || projections[j].w.kind != kind)
        continue;
      done[j] = true;
      parts.at[parts.count++] = {.data = projections[j].w.data,
                                 .y = projections[j].y,
                                 .rows = projections[j].w.rows};
      total_blocks += (projections[j].w.rows + kRowGroup - 1) / kRowGroup;
    }
    DispatchParts(kind, parts, total_blocks, x, cols, rows, stream);
  }
}

void EmbedGgml(const DeviceGgml& table, const std::int32_t* tokens, float* x,
               std::uint32_t rows, float eps, hipStream_t stream,
               bool normalize) {
  if (table.cols > kMaxNormColumns || table.cols % kGroup != 0)
    throw std::invalid_argument("EmbedGgml: row too wide");
  const GgmlKind Embed_kind = table.kind;
  MUSE_GGML_DISPATCH(Embed, table, tokens, x, rows, eps, stream, normalize);
}

}  // namespace gufo::models::muse_glimmer::rocm
