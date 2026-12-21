#include "hip/ggml_gemv.hpp"

#include <algorithm>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <mutex>
#include <stdexcept>

#include "hip/device.hip.hpp"
#include "hip/layers.hpp"

// Products of GGML-quantized weights with FP32 activations. A wave takes one
// weight row; lane l decodes 8 consecutive values of each 256 of the row,
// multiplies them by the activations and adds them in a fixed order, and the
// lanes' sums meet in a fixed tree. Nothing here depends on the number of
// activation rows.
namespace gufo::models::muse_glimmer::rocm {
namespace {

constexpr std::uint32_t kRowsPerBlock = kWaves;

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

__device__ __forceinline__ std::uint16_t Load16(const std::uint8_t* at) {
  return static_cast<std::uint16_t>(at[0] | (at[1] << 8));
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

/// Values e .. e + 7 of a row, `e` a multiple of 8, as ggml dequantizes them.
template<GgmlKind K>
__device__ __forceinline__ void Decode8(const std::uint8_t* row,
                                        std::uint32_t e, float (&out)[8]) {
  if constexpr (K == GgmlKind::kF32) {
    const float4 a = *reinterpret_cast<const float4*>(row + 4 * e);
    const float4 b = *reinterpret_cast<const float4*>(row + 4 * e + 16);
    out[0] = a.x, out[1] = a.y, out[2] = a.z, out[3] = a.w;
    out[4] = b.x, out[5] = b.y, out[6] = b.z, out[7] = b.w;
  } else if constexpr (K == GgmlKind::kF16) {
    const uint4 v = *reinterpret_cast<const uint4*>(row + 2 * e);
    const std::uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 8; ++i)
      out[i] = Half(static_cast<std::uint16_t>(words[i / 2] >> (16 * (i % 2))));
  } else if constexpr (K == GgmlKind::kBF16) {
    const uint4 v = *reinterpret_cast<const uint4*>(row + 2 * e);
    const std::uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 8; ++i)
      out[i] = __uint_as_float((words[i / 2] >> (16 * (i % 2))) << 16U);
  } else if constexpr (K == GgmlKind::kQ8_0) {
    const std::uint8_t* b = row + (e / 32) * 34;
    const float d = Half(Load16(b));
    const auto* q = reinterpret_cast<const std::int8_t*>(b + 2 + e % 32);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      out[i] = d * static_cast<float>(q[i]);
  } else if constexpr (K == GgmlKind::kQ4_0 || K == GgmlKind::kIQ4_NL) {
    const std::uint8_t* b = row + (e / 32) * 18;
    const float d = Half(Load16(b));
    const std::uint32_t o = e % 32;
    const std::uint8_t* q = b + 2 + (o % 16);
    const std::uint32_t shift = o < 16 ? 0 : 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const std::uint32_t nibble = (q[i] >> shift) & 0xFU;
      out[i] = K == GgmlKind::kQ4_0
                   ? d * static_cast<float>(static_cast<int>(nibble) - 8)
                   : d * static_cast<float>(kIq4Values[nibble]);
    }
  } else if constexpr (K == GgmlKind::kQ4_K || K == GgmlKind::kQ5_K) {
    constexpr std::uint32_t kBytes = K == GgmlKind::kQ4_K ? 144 : 176;
    const std::uint8_t* b = row + (e / 256) * kBytes;
    const std::uint32_t at = e % 256;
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
    const std::uint8_t* qs = b + (K == GgmlKind::kQ4_K ? 16 : 48);
    const std::uint8_t* qh = b + 16;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      std::uint32_t q = (qs[32 * group + inside + i] >> (4 * half)) & 0xFU;
      if constexpr (K == GgmlKind::kQ5_K)
        q += ((qh[inside + i] >> sub) & 1U) << 4U;
      out[i] = scale * static_cast<float>(q) - min;
    }
  } else if constexpr (K == GgmlKind::kQ6_K) {
    const std::uint8_t* b = row + (e / 256) * 210;
    const std::uint32_t at = e % 256;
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
    const std::uint8_t* b = row + (e / 256) * 110;
    const std::uint32_t at = e % 256;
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
    const std::uint8_t* b = row + (e / 256) * 136;
    const std::uint32_t at = e % 256;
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

/// `R` activation rows (the first `rows` live), one wave per weight row.
template<GgmlKind K, int R>
__global__ void __launch_bounds__(kThreads)
    GemvKernel(const std::uint8_t* __restrict__ w, std::size_t row_bytes,
               const float* __restrict__ x, float* __restrict__ y,
               std::uint32_t m, std::uint32_t cols, int rows) {
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t row = blockIdx.x * kRowsPerBlock + threadIdx.x / kLanes;
  if (row >= m)
    return;
  const std::uint8_t* const mine = w + std::size_t{row} * row_bytes;
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r)
    acc[r] = 0.0F;
  for (std::uint32_t at = lane * 8; at < cols; at += kGroup) {
    float values[8];
    Decode8<K>(mine, at, values);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (r < rows) {
        const float4 a = *reinterpret_cast<const float4*>(
            x + std::size_t{static_cast<std::uint32_t>(r)} * cols + at);
        const float4 b = *reinterpret_cast<const float4*>(
            x + std::size_t{static_cast<std::uint32_t>(r)} * cols + at + 4);
        float sum = acc[r];
        sum = fmaf(values[0], a.x, sum);
        sum = fmaf(values[1], a.y, sum);
        sum = fmaf(values[2], a.z, sum);
        sum = fmaf(values[3], a.w, sum);
        sum = fmaf(values[4], b.x, sum);
        sum = fmaf(values[5], b.y, sum);
        sum = fmaf(values[6], b.z, sum);
        sum = fmaf(values[7], b.w, sum);
        acc[r] = sum;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float total = WaveSum(acc[r]);
    if (lane == 0 && r < rows)
      y[std::size_t{static_cast<std::uint32_t>(r)} * m + row] = total;
  }
}

template<GgmlKind K>
void Launch(const DeviceGgml& w, const float* x, float* y, std::uint32_t rows,
            hipStream_t stream) {
  const std::size_t row_bytes = GgmlRowBytes(K, w.cols);
  const std::uint32_t blocks = (w.rows + kRowsPerBlock - 1) / kRowsPerBlock;
#define MUSE_GGML_LAUNCH(R)                          \
  GemvKernel<K, R><<<blocks, kThreads, 0, stream>>>( \
      w.data, row_bytes, x, y, w.rows, w.cols, static_cast<int>(rows))
  if (rows == 1) {
    MUSE_GGML_LAUNCH(1);
  } else if (rows <= 2) {
    MUSE_GGML_LAUNCH(2);
  } else if (rows <= 4) {
    MUSE_GGML_LAUNCH(4);
  } else if (rows <= 8) {
    MUSE_GGML_LAUNCH(8);
  } else {
    MUSE_GGML_LAUNCH(16);
  }
#undef MUSE_GGML_LAUNCH
  CheckLaunch("ProjectGgml");
}

using Half16 = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using Float8 = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ Half16 LoadHalf16(const _Float16* at) {
  uint4 words[2] = {reinterpret_cast<const uint4*>(at)[0],
                    reinterpret_cast<const uint4*>(at)[1]};
  Half16 out;
  __builtin_memcpy(&out, words, sizeof(out));
  return out;
}

__device__ __forceinline__ _Float16 ToHalf(float value) {
  return __builtin_bit_cast(_Float16, SaturateToHalf(value));
}

/// Tiled FP16 WMMA prefill GEMM: y[rows][m] = x[rows][cols] * W[m][cols]^T.
/// One block computes a 64 (M) x 128 (N) tile; 8 waves arranged 4 (M) x 2 (N),
/// each holding four 16 x 16 FP32 accumulators.
template<GgmlKind K>
__global__ void __launch_bounds__(kThreads)
    GemmKernel(const std::uint8_t* __restrict__ w, std::size_t row_bytes,
               const float* __restrict__ x, float* __restrict__ y,
               std::uint32_t m, std::uint32_t cols, std::uint32_t rows) {
  constexpr std::uint32_t kBm = 64;
  constexpr std::uint32_t kBn = 128;
  constexpr std::uint32_t kBk = 32;
  constexpr std::uint32_t kStride = kBk + 8;  // avoids LDS bank conflicts
  __shared__ _Float16 s_w[kBm][kStride];
  __shared__ _Float16 s_x[kBn][kStride];

  const std::uint32_t m0 = blockIdx.x * kBm;
  const std::uint32_t n0 = blockIdx.y * kBn;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t wave = tid / kLanes;
  const std::uint32_t lane = tid % kLanes;
  const std::uint32_t wm = wave / 2;  // 0..3 -> 16 M rows
  const std::uint32_t wn = wave % 2;  // 0..1 -> 64 N tokens
  const std::uint32_t sub = lane % 16;
  const std::uint32_t half = lane / 16;

  // Cooperative load coordinates: 256 threads load 64x32 weights (1x8 each)
  // and 128x32 activations (2x8 each).
  const std::uint32_t load_row = tid / 4;        // 0..63
  const std::uint32_t load_col = (tid % 4) * 8;  // 0, 8, 16, 24

  Float8 acc[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    acc[j] = Float8{0, 0, 0, 0, 0, 0, 0, 0};

  const std::uint32_t w_row = m0 + load_row;
  const std::uint8_t* const w_ptr =
      w_row < m ? w + std::size_t{w_row} * row_bytes : nullptr;

  for (std::uint32_t k0 = 0; k0 < cols; k0 += kBk) {
    if (w_ptr != nullptr) {
      float vals[8];
      Decode8<K>(w_ptr, k0 + load_col, vals);
#pragma unroll
      for (int i = 0; i < 8; ++i)
        s_w[load_row][load_col + i] = ToHalf(vals[i]);
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        s_w[load_row][load_col + i] = _Float16(0.0F);
    }

#pragma unroll
    for (std::uint32_t p = 0; p < 2; ++p) {
      const std::uint32_t xr = load_row + p * 64;
      const std::uint32_t n = n0 + xr;
      if (n < rows) {
        const float* const xp = x + std::size_t{n} * cols + k0 + load_col;
        const float4 a = *reinterpret_cast<const float4*>(xp);
        const float4 b = *reinterpret_cast<const float4*>(xp + 4);
        s_x[xr][load_col + 0] = ToHalf(a.x);
        s_x[xr][load_col + 1] = ToHalf(a.y);
        s_x[xr][load_col + 2] = ToHalf(a.z);
        s_x[xr][load_col + 3] = ToHalf(a.w);
        s_x[xr][load_col + 4] = ToHalf(b.x);
        s_x[xr][load_col + 5] = ToHalf(b.y);
        s_x[xr][load_col + 6] = ToHalf(b.z);
        s_x[xr][load_col + 7] = ToHalf(b.w);
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          s_x[xr][load_col + i] = _Float16(0.0F);
      }
    }
    __syncthreads();

#pragma unroll
    for (std::uint32_t ks = 0; ks < 2; ++ks) {
      const Half16 a = LoadHalf16(&s_w[wm * 16 + sub][ks * 16]);
#pragma unroll
      for (std::uint32_t j = 0; j < 4; ++j) {
        const Half16 b = LoadHalf16(&s_x[wn * 64 + j * 16 + sub][ks * 16]);
        acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[j]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (std::uint32_t j = 0; j < 4; ++j) {
    const std::uint32_t n = n0 + wn * 64 + j * 16 + sub;
    if (n < rows) {
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        const std::uint32_t r = m0 + wm * 16 + 2 * i + half;
        if (r < m)
          y[std::size_t{n} * m + r] = acc[j][i];
      }
    }
  }
}

template<GgmlKind K>
void Run(const DeviceGgml& w, const float* x, float* y, std::uint32_t rows,
         hipStream_t stream) {
  if (rows <= kMaxGemvRows) {
    Launch<K>(w, x, y, rows, stream);
    return;
  }
  const std::size_t row_bytes = GgmlRowBytes(K, w.cols);
  const dim3 grid((w.rows + 63) / 64, (rows + 127) / 128);
  GemmKernel<K><<<grid, kThreads, 0, stream>>>(w.data, row_bytes, x, y, w.rows,
                                               w.cols, rows);
  CheckLaunch("ProjectGgml");
}

/// One block per token.
template<GgmlKind K>
__global__ void __launch_bounds__(kThreads)
    EmbedKernel(const std::uint8_t* __restrict__ table, std::size_t row_bytes,
                const std::int32_t* __restrict__ tokens, float* x,
                std::uint32_t cols, float eps, bool normalize) {
  __shared__ float scratch[kWaves];
  const std::uint8_t* const row =
      table + static_cast<std::size_t>(tokens[blockIdx.x]) * row_bytes;
  float* const out = x + std::size_t{blockIdx.x} * cols;
  float squares = 0.0F;
  for (std::uint32_t at = threadIdx.x * 8; at < cols; at += kThreads * 8) {
    float values[8];
    Decode8<K>(row, at, values);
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
  EmbedKernel<K><<<rows, kThreads, 0, stream>>>(
      t.data, GgmlRowBytes(K, t.cols), tokens, x, t.cols, eps, normalize);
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

void ProjectGgml(const DeviceGgml& w, const float* x, float* y,
                 std::uint32_t rows, hipStream_t stream) {
  if (w.cols % kGroup != 0 || rows == 0)
    throw std::invalid_argument("muse_glimmer: unsupported GGML projection");
  const GgmlKind Run_kind = w.kind;
  MUSE_GGML_DISPATCH(Run, w, x, y, rows, stream);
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
