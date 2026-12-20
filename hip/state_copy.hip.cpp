#include "hip/state_copy.hpp"

#include "hip/device.hip.hpp"

namespace gufo::models::muse_glimmer::rocm {
namespace {

/// One block per (position, layer); a thread moves pairs of components.
template<bool kLoad>
__global__ void __launch_bounds__(kThreads)
    StateKernel(StateRows s, std::uint32_t first, std::uint32_t* rows) {
  const std::uint32_t layer = blockIdx.x % s.count;
  const std::uint32_t row = blockIdx.x / s.count;
  const std::uint32_t position = first + row;
  const std::uint32_t slot = position % kKeyTile;
  const KvView view = s.layers[layer];
  const std::size_t tile =
      std::size_t{position / kKeyTile % view.ring_tiles} * s.kv_heads;
  if (view.packed) {
    // Per head: 16 uint32_t codes + 4 uint32_t meta = 20 uint32_t, for K and V.
    constexpr std::uint32_t kCodesPerHead = kHeadDim / 8;               // 16
    constexpr std::uint32_t kWordsPerHead = kCodesPerHead + kKvGroups;  // 20
    const std::uint32_t words = 2 * s.kv_heads * kWordsPerHead;
    std::uint32_t* const line = rows + std::size_t{blockIdx.x} * words;
    for (std::uint32_t w = threadIdx.x; w < words; w += kThreads) {
      const std::uint32_t h = w / kWordsPerHead;
      const std::uint32_t off = w % kWordsPerHead;
      const bool value = h >= s.kv_heads;
      const std::uint32_t head = value ? h - s.kv_heads : h;
      const std::size_t slot_base = (tile + head) * kKeyTile + slot;
      std::uint32_t* ptr =
          off < kCodesPerHead
              ? reinterpret_cast<std::uint32_t*>(value ? view.v : view.k) +
                    slot_base * kCodesPerHead + off
              : (value ? view.v_meta : view.k_meta) + slot_base * kKvGroups +
                    (off - kCodesPerHead);
      if constexpr (kLoad)
        *ptr = line[w];
      else
        line[w] = *ptr;
    }
    return;
  }
  const std::uint32_t pairs = s.kv_heads * kHeadDim;  // keys and values
  std::uint32_t* const line = rows + std::size_t{blockIdx.x} * pairs;
  for (std::uint32_t p = threadIdx.x; p < pairs; p += kThreads) {
    const std::uint32_t head = p / (kHeadDim / 2);
    const std::uint32_t dim = p % (kHeadDim / 2) * 2;
    const bool value = head >= s.kv_heads;
    const std::size_t base =
        (tile + (value ? head - s.kv_heads : head)) * kKeyTile * kHeadDim;
    std::uint16_t* const a = value ? view.v + base + dim * kKeyTile + slot
                                   : view.k + base + slot * kHeadDim + dim;
    std::uint16_t* const b = a + (value ? kKeyTile : 1);
    if constexpr (kLoad) {
      const std::uint32_t both = line[p];
      *a = static_cast<std::uint16_t>(both);
      *b = static_cast<std::uint16_t>(both >> 16);
    } else {
      line[p] = *a | std::uint32_t{*b} << 16;
    }
  }
}

}  // namespace

void CopyStateOut(const StateRows& state, std::uint32_t first,
                  std::uint32_t rows, void* out, hipStream_t stream) {
  StateKernel<false><<<rows * state.count, kThreads, 0, stream>>>(
      state, first, static_cast<std::uint32_t*>(out));
  CheckLaunch("CopyStateOut");
}

void CopyStateIn(const StateRows& state, std::uint32_t first,
                 std::uint32_t rows, const void* in, hipStream_t stream) {
  StateKernel<true><<<rows * state.count, kThreads, 0, stream>>>(
      state, first,
      const_cast<std::uint32_t*>(static_cast<const std::uint32_t*>(in)));
  CheckLaunch("CopyStateIn");
}

}  // namespace gufo::models::muse_glimmer::rocm
