#ifndef GUFO_MODELS_MUSE_GLIMMER_VISION_KERNELS_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_VISION_KERNELS_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::muse_glimmer::vision {

/// The head width the attention kernel is written for.
inline constexpr std::uint32_t kHeadDim = 96;
inline constexpr std::uint32_t kAxisPairs = kHeadDim / 4;
/// Windows start at multiples of this, and scratch rows come in as many.
inline constexpr std::uint32_t kSlotTile = 64;
/// Matrix columns come in multiples of this, and rows as well.
inline constexpr std::uint32_t kGemmTile = 32;
/// Marks a slot without a patch.
inline constexpr std::uint32_t kNoPatch = 0xFFFFFFFFU;

/// Every `half` row is binary16, saturated. All kernels take rows of `count`
/// slots, where a slot is a patch in the encoder's order or padding.

/// [count][patch values, padded to `padded`] of RGB8 pixels scaled to -1..1.
/// `order` gives each slot's raster patch.
void Patchify(const std::uint8_t* pixels, const std::uint32_t* order,
              std::uint16_t* half, std::uint32_t count,
              std::uint32_t patches_across, std::uint32_t patch_size,
              std::uint32_t padded, hipStream_t stream);

struct PositionTap {
  std::uint32_t row;
  float weight;
};
/// x[slot] = norm(patches[slot] + its four taps of `table`); zero for padding.
void Embed(const float* patches, const std::uint32_t* order,
           const PositionTap* taps, const float* table, const float* gain,
           const float* bias, float eps, float* x, std::uint32_t count,
           std::uint32_t width, hipStream_t stream);

void LayerNorm(const float* x, const float* gain, const float* bias, float eps,
               std::uint16_t* half, std::uint32_t count, std::uint32_t width,
               hipStream_t stream);

/// out[row][m] = sum over k of half[row][k] weights[m][k], with binary16
/// weights and FP32 sums. `m` and `k` are multiples of kGemmTile. Weights are
/// stored by rocm::GroupRows in units of kGemmTile columns.
void Multiply(const std::uint16_t* weights, const std::uint16_t* half,
              float* out, std::uint32_t count, std::uint32_t m, std::uint32_t k,
              hipStream_t stream);

/// x[row][m] += Multiply + bias.
void MultiplyAdd(const std::uint16_t* weights, const float* bias,
                 const std::uint16_t* half, float* x, std::uint32_t count,
                 std::uint32_t m, std::uint32_t k, hipStream_t stream);
/// out[row][m] = gelu(Multiply + bias), binary16; `bias` may be null.
void MultiplyGelu(const std::uint16_t* weights, const float* bias,
                  const std::uint16_t* half, std::uint16_t* out,
                  std::uint32_t count, std::uint32_t m, std::uint32_t k,
                  hipStream_t stream);

/// Queries and keys [heads][slots][kHeadDim] and values
/// [heads][kHeadDim][slots], binary16.
struct AttentionRows {
  std::uint16_t *q, *k, *v;
  std::uint32_t slots;
};
/// Adds the biases to `qkv`, [count][q | k | v], rotates queries and keys by
/// their patch's column and row, scales the queries by 1 / sqrt(kHeadDim) and
/// stores all at slot `first` onwards. `turns` is the cosine and sine
/// [position][kAxisPairs].
void PlaceQkv(const float* qkv, const float* bias, const std::uint32_t* order,
              const float2* turns, std::uint32_t patches_across,
              const AttentionRows& rows, std::uint32_t first,
              std::uint32_t count, std::uint32_t heads, hipStream_t stream);

/// half[slot][heads * kHeadDim]. `windows` holds, per kSlotTile slots, the
/// first and end slot they attend to, multiples of kSlotTile; null attends to
/// all. Padding is never attended to.
void Attend(const AttentionRows& rows, const std::uint32_t* order,
            const uint2* windows, std::uint16_t* half, std::uint32_t heads,
            hipStream_t stream);

/// Token rows [count][width * merge^2] of tokens `first` onwards: column
/// d * merge^2 + s is column d of the token's patch s. `slots` gives each
/// raster patch's slot.
void MergePatches(const std::uint16_t* patches, const std::uint32_t* slots,
                  std::uint32_t patches_across, std::uint32_t merge,
                  std::uint16_t* half, std::uint32_t first, std::uint32_t count,
                  std::uint32_t width, hipStream_t stream);
void RmsNorm(const float* x, float eps, float* out, std::uint32_t count,
             std::uint32_t width, hipStream_t stream);

}  // namespace gufo::models::muse_glimmer::vision

#endif  // GUFO_MODELS_MUSE_GLIMMER_VISION_KERNELS_HPP_
