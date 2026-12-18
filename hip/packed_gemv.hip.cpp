#include "hip/packed_gemv.hpp"

#include <hip/hip_fp16.h>

#include <stdexcept>
#include <string>

namespace gufo::models::muse_glimmer::rocm {
namespace {

constexpr std::uint32_t kGroup = 256;
constexpr std::uint32_t kLanes = 32;  // one wave; also words per group
constexpr std::uint32_t kThreads = 256;

void Check(hipError_t status, const char* what) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string(what) + ": " +
                             hipGetErrorString(status));
}

__device__ __forceinline__ float Half(std::uint16_t bits) {
  return __half2float(*reinterpret_cast<const __half*>(&bits));
}

/// One block per activation row.
__global__ void QuantizeKernel(const float* x, std::uint32_t* codes,
                               float* sums, float* scales, std::uint32_t cols) {
  __shared__ float tops[kThreads];
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t id = threadIdx.x;
  x += std::size_t{row} * cols;
  float top = 0.0F;
  for (std::uint32_t i = id; i < cols; i += kThreads)
    top = fmaxf(top, fabsf(x[i]));
  tops[id] = top;
  __syncthreads();
  for (std::uint32_t step = kThreads / 2; step > 0; step /= 2) {
    if (id < step)
      tops[id] = fmaxf(tops[id], tops[id + step]);
    __syncthreads();
  }
  const float scale =
      __half2float(__float2half(fmaxf(tops[0] / 127.0F, 0x1p-24F)));
  if (id == 0)
    scales[row] = scale;

  // Eight waves, each on its own groups; lane l packs columns 8l .. 8l+7.
  const std::uint32_t lane = id % kLanes;
  codes += std::size_t{row} * (cols / 4);
  sums += std::size_t{row} * (cols / kGroup);
  for (std::uint32_t g = id / kLanes; g < cols / kGroup;
       g += kThreads / kLanes) {
    std::uint32_t words[2] = {0, 0};
    int sum = 0;
    for (std::uint32_t i = 0; i < 8; ++i) {
      const float value = x[g * kGroup + lane * 8 + i] / scale;
      const int code =
          static_cast<int>(fminf(fmaxf(rintf(value), -127.0F), 127.0F));
      words[i % 2] |= (static_cast<std::uint32_t>(code) & 0xFFU)
                      << (8 * (i / 2));
      sum += code;
    }
    codes[(g * kLanes + lane) * 2] = words[0];
    codes[(g * kLanes + lane) * 2 + 1] = words[1];
    for (std::uint32_t step = kLanes / 2; step > 0; step /= 2)
      sum += __shfl_xor(sum, step, kLanes);
    if (lane == 0)
      sums[g] = static_cast<float>(sum);
  }
}

/// One wave per weight row. Lane l reads word l of every group, so a wave
/// reads the row's codes front to back in whole 128-byte lines.
template<std::uint32_t kRows>
__global__ void GemvKernel(const std::uint32_t* __restrict__ codes,
                           const std::uint16_t* __restrict__ scales,
                           const std::uint16_t* __restrict__ offsets,
                           const std::uint32_t* __restrict__ x,
                           const float* __restrict__ x_sums,
                           const float* __restrict__ x_scales,
                           float* __restrict__ y, std::uint32_t m,
                           std::uint32_t cols) {
  const std::uint32_t row =
      blockIdx.x * (kThreads / kLanes) + threadIdx.x / kLanes;
  if (row >= m)
    return;
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t groups = cols / kGroup;
  const std::uint32_t x_stride = cols / 4;
  codes += std::size_t{row} * (cols / 8) + lane;
  scales += std::size_t{row} * groups;
  offsets += std::size_t{row} * groups;

  float total[kRows];
  for (float& value : total)
    value = 0.0F;
  // Every supported width has an even number of groups.
  for (std::uint32_t g = 0; g < groups; g += 2) {
    const std::uint32_t word[2] = {codes[g * kLanes], codes[(g + 1) * kLanes]};
    const float scale[2] = {Half(scales[g]), Half(scales[g + 1])};
#pragma unroll
    for (std::uint32_t i = 0; i < 2; ++i) {
      const std::uint32_t even = word[i] & 0x0F0F0F0FU;
      const std::uint32_t odd = (word[i] >> 4) & 0x0F0F0F0FU;
      const std::uint32_t at = ((g + i) * kLanes + lane) * 2;
#pragma unroll
      for (std::uint32_t t = 0; t < kRows; ++t) {
        int sum = __builtin_amdgcn_sudot4(true, x[t * x_stride + at], false,
                                          even, 0, false);
        sum = __builtin_amdgcn_sudot4(true, x[t * x_stride + at + 1], false,
                                      odd, sum, false);
        total[t] = fmaf(static_cast<float>(sum), scale[i], total[t]);
      }
    }
  }
  // The fractional offsets: lane l takes groups l, l + 32, ...
  for (std::uint32_t g = lane; g < groups; g += kLanes) {
    const float shift = Half(scales[g]) * Half(offsets[g]);
#pragma unroll
    for (std::uint32_t t = 0; t < kRows; ++t)
      total[t] = fmaf(x_sums[t * groups + g], shift, total[t]);
  }
#pragma unroll
  for (std::uint32_t t = 0; t < kRows; ++t) {
    float sum = total[t];
    for (std::uint32_t step = kLanes / 2; step > 0; step /= 2)
      sum += __shfl_xor(sum, step, kLanes);
    if (lane == 0)
      y[std::size_t{t} * m + row] = sum * x_scales[t];
  }
}

template<std::uint32_t kRows>
void Launch(const DeviceMatrix& w, const DeviceActivations& x, float* y,
            hipStream_t stream) {
  constexpr std::uint32_t kBlockRows = kThreads / kLanes;
  GemvKernel<kRows>
      <<<(w.rows + kBlockRows - 1) / kBlockRows, kThreads, 0, stream>>>(
          w.codes, w.scale, w.offset, x.codes, x.sums, x.scale, y, w.rows,
          w.cols);
  Check(hipGetLastError(), "PackedGemv");
}

}  // namespace

void QuantizeActivationRows(const float* x, const DeviceActivations& out,
                            std::uint32_t rows, std::uint32_t cols,
                            hipStream_t stream) {
  QuantizeKernel<<<rows, kThreads, 0, stream>>>(x, out.codes, out.sums,
                                                out.scale, cols);
  Check(hipGetLastError(), "QuantizeActivationRows");
}

bool LaunchPackedGemv(const DeviceMatrix& w, const DeviceActivations& x,
                      float* y, std::uint32_t rows, hipStream_t stream) {
  if (rows == 0 || rows > kMaxGemvRows || w.rows == 0 || w.cols == 0 ||
      w.cols % (2 * kGroup) != 0)
    return false;
  // Other widths run as several passes, one per set bit; a row's result
  // is the same in either.
  std::uint32_t done = 0;
  for (const std::uint32_t width : {16U, 8U, 4U, 2U, 1U}) {
    if ((rows & width) == 0)
      continue;
    const DeviceActivations part{
        .codes = x.codes + std::size_t{done} * (w.cols / 4),
        .sums = x.sums + std::size_t{done} * (w.cols / kGroup),
        .scale = x.scale + done};
    float* out = y + std::size_t{done} * w.rows;
    switch (width) {
      case 16:
        Launch<16>(w, part, out, stream);
        break;
      case 8:
        Launch<8>(w, part, out, stream);
        break;
      case 4:
        Launch<4>(w, part, out, stream);
        break;
      case 2:
        Launch<2>(w, part, out, stream);
        break;
      default:
        Launch<1>(w, part, out, stream);
        break;
    }
    done += width;
  }
  return true;
}

}  // namespace gufo::models::muse_glimmer::rocm
