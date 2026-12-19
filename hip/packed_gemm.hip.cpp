#include "hip/packed_gemm.hpp"

#include <algorithm>

#include "hip/device.hip.hpp"

namespace gufo::models::muse_glimmer::rocm {
namespace {

using v4i = int __attribute__((ext_vector_type(4)));
using v8i = int __attribute__((ext_vector_type(8)));

constexpr int kBlock = static_cast<int>(kThreads);
constexpr int kRows = static_cast<int>(kRowGroup);  // weight rows of a block
constexpr int kTokens = 128;  // activation rows of a block
constexpr int kStage = 128;   // columns staged at a time, half a scale group
constexpr int kRowTiles = 2;  // 16-row tiles of a wave; four waves of rows
constexpr int kTokTiles = 4;  // 16-token tiles of a wave; two of tokens
constexpr int kCodeChunks = kStage / 32;  // 16-byte chunks of a staged row
constexpr int kActChunks = kStage / 16;
constexpr int kCodePer = kRows * kCodeChunks / kBlock;  // per thread
constexpr int kActPer = kTokens * kActChunks / kBlock;

/// Block (row group, token tile) computes that group of weight rows for tokens
/// [token0, +128). Each wave holds 32 rows by 64 tokens.
__launch_bounds__(kBlock) __global__
    void GemmKernel(Parts parts, const uint4* __restrict__ x,
                    const float* __restrict__ x_sums,
                    const float* __restrict__ x_scales, int cols, int batch,
                    int row_blocks, int tok_blocks, int sweep) {
  __shared__ uint4 s_codes[kRows][kCodeChunks];
  __shared__ uint4 s_acts[kTokens][kActChunks];
  __shared__ float2 s_scale[kRows];  // scale, scale * offset
  __shared__ float s_sum[kTokens];
  // Chunks are permuted so a read of one chunk of 8 rows covers every bank.
  const auto code_at = [](int row, int c) { return c ^ ((row >> 1) & 3); };
  const auto act_at = [](int token, int c) { return c ^ (token & 7); };

  const int index = static_cast<int>(blockIdx.x);
  const int strip = index / (row_blocks * sweep);
  const int within = index - strip * row_blocks * sweep;
  const int width = min(sweep, tok_blocks - strip * sweep);
  const PartRows w = FindRows(parts, within / width, cols);
  const int token0 = (strip * sweep + within % width) * kTokens;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int sub = lane & 15;
  const int half = lane >> 4;
  const int wave = tid >> 5;
  const int wave_row = (wave >> 1) * kRowTiles * 16;
  const int wave_tok = (wave & 1) * kTokTiles * 16;
  const int groups = cols / 256;
  const int stages = cols / kStage;

  uint4 code[kCodePer];
  uint4 act[kActPer];
  float2 scale = make_float2(0.0F, 0.0F);
  float sum = 0.0F;
  const auto fetch = [&](int stage) {
#pragma unroll
    for (int p = 0; p < kCodePer; ++p) {
      const int i = p * kBlock + tid;
      const int row = min(i / kCodeChunks, w.tall - 1);
      code[p] = w.codes[(std::size_t(stage / 2) * w.tall + row) * 8 +
                        stage % 2 * kCodeChunks + i % kCodeChunks];
    }
#pragma unroll
    for (int p = 0; p < kActPer; ++p) {
      const int i = p * kBlock + tid;
      const int token = token0 + i / kActChunks;
      act[p] = token < batch ? x[std::size_t(token) * (cols / 16) +
                                 stage * kActChunks + i % kActChunks]
                             : make_uint4(0, 0, 0, 0);
    }
    if (stage % 2 == 0) {
      const int g = stage / 2;
      if (tid < kRows) {
        scale = make_float2(0.0F, 0.0F);
        if (tid < w.tall) {
          scale.x = Half(w.scale[g * w.tall + tid]);
          scale.y = scale.x * Half(w.offset[g * w.tall + tid]);
        }
      }
      if (tid < kTokens) {
        sum = token0 + tid < batch
                  ? x_sums[std::size_t(token0 + tid) * groups + g]
                  : 0.0F;
      }
    }
  };
  const auto commit = [&](int stage) {
#pragma unroll
    for (int p = 0; p < kCodePer; ++p) {
      const int i = p * kBlock + tid;
      const int row = i / kCodeChunks;
      s_codes[row][code_at(row, i % kCodeChunks)] = code[p];
    }
#pragma unroll
    for (int p = 0; p < kActPer; ++p) {
      const int i = p * kBlock + tid;
      const int token = i / kActChunks;
      s_acts[token][act_at(token, i % kActChunks)] = act[p];
    }
    if (stage % 2 == 0) {
      if (tid < kRows)
        s_scale[tid] = scale;
      if (tid < kTokens)
        s_sum[tid] = sum;
    }
  };

  // A group's products: at most 256 * 15 * 127, far inside 32 bits.
  v8i acc[kRowTiles][kTokTiles];
  float total[kRowTiles][kTokTiles][8];
#pragma unroll
  for (int i = 0; i < kRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      acc[i][j] = v8i{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int l = 0; l < 8; ++l)
        total[i][j][l] = 0.0F;
    }
  }

  fetch(0);
  for (int stage = 0; stage < stages; ++stage) {
    commit(stage);
    __syncthreads();
    if (stage + 1 < stages)
      fetch(stage + 1);
    // Keeps those loads ahead of the matrix work instead of sunk below it.
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int c = 0; c < kCodeChunks; ++c) {
      // 32 columns of 16 rows: the even and odd nibbles of four words, in
      // the byte order of the activation codes.
      v4i a[kRowTiles][2];
#pragma unroll
      for (int i = 0; i < kRowTiles; ++i) {
        const int row = wave_row + i * 16 + sub;
        const uint4 word = s_codes[row][code_at(row, c)];
        constexpr std::uint32_t kLow = 0x0F0F0F0FU;
        a[i][0] = v4i{int(word.x & kLow), int((word.x >> 4) & kLow),
                      int(word.y & kLow), int((word.y >> 4) & kLow)};
        a[i][1] = v4i{int(word.z & kLow), int((word.z >> 4) & kLow),
                      int(word.w & kLow), int((word.w >> 4) & kLow)};
      }
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        const int token = wave_tok + j * 16 + sub;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint4 q = s_acts[token][act_at(token, 2 * c + h)];
          const v4i b{int(q.x), int(q.y), int(q.z), int(q.w)};
#pragma unroll
          for (int i = 0; i < kRowTiles; ++i)
            acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                false, a[i][h], true, b, acc[i][j], false);
        }
      }
    }
    if (stage % 2 == 1) {
      // Element l of a lane is row 2 l + half, token `sub` of the tile.
      float token_sum[kTokTiles];
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j)
        token_sum[j] = s_sum[wave_tok + j * 16 + sub];
#pragma unroll
      for (int i = 0; i < kRowTiles; ++i) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const float2 s = s_scale[wave_row + i * 16 + 2 * l + half];
#pragma unroll
          for (int j = 0; j < kTokTiles; ++j) {
            total[i][j][l] = fmaf(static_cast<float>(acc[i][j][l]), s.x,
                                  fmaf(token_sum[j], s.y, total[i][j][l]));
            acc[i][j][l] = 0;
          }
        }
      }
    }
    __syncthreads();
  }

  // Transposed through LDS, so a wave stores 32 outputs of one token at once:
  // a whole cache line. Rows are padded to spread the bank conflicts.
  constexpr int kPad = 36;
  __shared__ float s_out[4][16][kPad];
  // Waves of the two token halves take turns in the four row slots.
#pragma unroll
  for (int turn = 0; turn < 2; ++turn) {
    if ((wave & 1) == turn) {
      float (*out)[kPad] = s_out[wave >> 1];
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        const int token = token0 + wave_tok + j * 16;
        const float x_scale =
            token + sub < batch ? x_scales[token + sub] : 0.0F;
#pragma unroll
        for (int i = 0; i < kRowTiles; ++i) {
#pragma unroll
          for (int l = 0; l < 8; ++l)
            out[sub][i * 16 + 2 * l + half] = total[i][j][l] * x_scale;
        }
        __builtin_amdgcn_wave_barrier();
        const int row = w.first + wave_row + lane;
#pragma unroll
        for (int t = 0; t < 16; ++t) {
          if (row < w.rows && token + t < batch)
            w.y[std::size_t(token + t) * w.rows + row] = out[t][lane];
        }
        __builtin_amdgcn_wave_barrier();
      }
    }
    __syncthreads();
  }
}

}  // namespace

bool LaunchPackedGemm(std::span<const Projection> projections,
                      const DeviceActivations& x, std::uint32_t rows,
                      hipStream_t stream, std::uint32_t sweep) {
  Parts parts;
  std::uint32_t row_blocks = 0;
  if (rows == 0 || sweep == 0 || !Collect(projections, &parts, &row_blocks))
    return false;
  const std::uint32_t tok_blocks = (rows + kTokens - 1) / kTokens;
  GemmKernel<<<row_blocks * tok_blocks, kThreads, 0, stream>>>(
      parts, reinterpret_cast<const uint4*>(x.codes), x.sums, x.scale,
      static_cast<int>(projections[0].w.cols), static_cast<int>(rows),
      static_cast<int>(row_blocks), static_cast<int>(tok_blocks),
      static_cast<int>(std::min(sweep, tok_blocks)));
  CheckLaunch("PackedGemm");
  return true;
}

void Project(std::initializer_list<Projection> projections,
             const DeviceActivations& x, std::uint32_t rows,
             hipStream_t stream) {
  const std::span<const Projection> all(projections.begin(),
                                        projections.size());
  if (!(rows <= kMaxGemvRows ? LaunchPackedGemv(all, x, rows, stream)
                             : LaunchPackedGemm(all, x, rows, stream)))
    throw std::logic_error("muse_glimmer: unsupported projection");
}

}  // namespace gufo::models::muse_glimmer::rocm
