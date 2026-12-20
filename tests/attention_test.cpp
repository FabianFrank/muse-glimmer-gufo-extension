// Keys outside a row's reach, and the batch a row is in, must not change a bit
// of its attention. Compared before anything rounds the output, which would
// hide most differences.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "check.hpp"
#include "hip/layers.hpp"

using namespace gufo::models::muse_glimmer;

namespace {

constexpr std::uint32_t kKvHeads = 2;
constexpr std::uint32_t kRing = 8;  // tiles
constexpr std::uint32_t kWindow = 60;
constexpr rocm::KeySegments kEven{32, 32, 0};
constexpr std::size_t kHalf =
    std::size_t{kRing} * rocm::kKeyTile * kKvHeads * rocm::kHeadDim;

template<class T>
class Device {
public:
  explicit Device(const std::vector<T>& values) : size_(values.size()) {
    CHECK(hipMalloc(reinterpret_cast<void**>(&data), size_ * sizeof(T)) ==
          hipSuccess);
    CHECK(hipMemcpy(data, values.data(), size_ * sizeof(T),
                    hipMemcpyHostToDevice) == hipSuccess);
  }
  ~Device() { (void)hipFree(data); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  [[nodiscard]] std::vector<T> Read() const {
    std::vector<T> out(size_);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    CHECK(hipMemcpy(out.data(), data, size_ * sizeof(T),
                    hipMemcpyDeviceToHost) == hipSuccess);
    return out;
  }
  T* data{nullptr};

private:
  std::size_t size_;
};

std::uint16_t Half(float value) {
  return __builtin_bit_cast(std::uint16_t, static_cast<_Float16>(value));
}

/// A row gives the same bits alone and in any batch, also where the segments
/// change size, and its keys are all read once: one segment over all of them
/// gives the same values but for rounding.
void TestBatches(const std::vector<std::uint16_t>& keys,
                 const std::vector<std::uint16_t>& values,
                 const std::vector<std::uint16_t>& queries) {
  constexpr std::uint32_t kPositions = kRing * rocm::kKeyTile;
  constexpr rocm::KeySegments kSplit{16, 32, 64};
  constexpr rocm::KeySegments kOne{kPositions, kPositions, 0};
  static_assert(kSplit.Of(63) == 3 && kSplit.Of(64) == 4 &&
                kSplit.Of(95) == 4 && kSplit.Of(96) == 5);
  static_assert(kSplit.Start(4) == 64 && kSplit.Start(5) == 96);
  constexpr std::size_t kRow =
      std::size_t{kKvHeads} * rocm::kShare * rocm::kHeadDim;
  const Device<std::uint16_t> k(keys);
  const Device<std::uint16_t> v(values);
  const Device<std::uint16_t> q(queries);
  const Device<float> gate(std::vector<float>(queries.size(), 0.0F));
  const Device<float> partials(std::vector<float>(
      rocm::AttentionPartialFloats(kKvHeads, kPositions, kSplit), 0.0F));
  for (const std::uint32_t window : {0U, kWindow}) {
    const auto run = [&](std::uint32_t first, std::uint32_t rows,
                         const rocm::KeySegments& segments) {
      const Device<float> out(std::vector<float>(rows * kRow, 0.0F));
      rocm::Attention({.q = q.data + first * kRow,
                       .gate = gate.data,
                       .cache = {.k = k.data, .v = v.data, .ring_tiles = kRing},
                       .out = out.data,
                       .partials = partials.data,
                       .rows = rows,
                       .kv_heads = kKvHeads,
                       .first_position = first,
                       .window = window,
                       .segments = segments},
                      nullptr);
      return out.Read();
    };
    std::vector<float> alone;
    for (std::uint32_t position = 0; position < kPositions; ++position) {
      const auto row = run(position, 1, kSplit);
      const auto whole = run(position, 1, kOne);
      for (std::size_t i = 0; i < kRow; ++i)
        CHECK(std::fabs(row[i] - whole[i]) < 2e-3F);  // binary16 weights
      alone.insert(alone.end(), row.begin(), row.end());
    }
    for (const std::uint32_t rows : {2U, 5U, 16U}) {
      for (std::uint32_t first = 0; first + rows <= kPositions; ++first) {
        const auto batch = run(first, rows, kSplit);
        const bool same = std::memcmp(batch.data(), &alone[first * kRow],
                                      batch.size() * sizeof(float)) == 0;
        if (!same)
          std::fprintf(stderr, "%u rows at %u, window %u: not as alone\n", rows,
                       first, window);
        CHECK(same);
      }
    }
  }
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
    return 77;
  std::mt19937 random(5);
  std::normal_distribution<float> normal;
  const auto halves = [&](std::size_t count, float size) {
    std::vector<std::uint16_t> out(count);
    for (auto& value : out)
      value = Half(size * normal(random));
    return out;
  };
  const auto keys = halves(kHalf, 0.2F);
  const auto values = halves(kHalf, 1.0F);
  TestBatches(keys, values,
              halves(std::size_t{kRing} * rocm::kKeyTile * kKvHeads *
                         rocm::kShare * rocm::kHeadDim,
                     1.0F));
  const Device<std::uint16_t> k(keys);
  // The last case takes the path of wide passes.
  for (const std::uint32_t rows : {1U, 3U, 5U, 16U, 20U}) {
    for (const std::uint32_t first : {0U, 7U, 70U, 102U}) {
      const std::size_t floats =
          std::size_t{rows} * kKvHeads * rocm::kShare * rocm::kHeadDim;
      const Device<std::uint16_t> q(halves(floats, 1.0F));
      const Device<float> gate(std::vector<float>(floats, 0.0F));
      const Device<float> partials(std::vector<float>(
          rocm::AttentionPartialFloats(kKvHeads, 128, kEven), 0.0F));
      const auto run = [&](const std::vector<std::uint16_t>& v_host) {
        const Device<std::uint16_t> v(v_host);
        const Device<float> out(std::vector<float>(floats, 0.0F));
        rocm::Attention(
            {.q = q.data,
             .gate = gate.data,
             .cache = {.k = k.data, .v = v.data, .ring_tiles = kRing},
             .out = out.data,
             .partials = partials.data,
             .rows = rows,
             .kv_heads = kKvHeads,
             .first_position = first,
             .window = kWindow,
             .segments = kEven},
            nullptr);
        return out.Read();
      };
      // Components run over tiles, KV heads, dimensions, then keys.
      const auto fill = [&](std::uint16_t excluded) {
        auto out = values;
        const std::uint32_t oldest =
            first + 1 > kWindow ? first + 1 - kWindow : 0;
        for (std::size_t i = 0; i < out.size(); ++i) {
          const std::size_t tile =
              i / (kKvHeads * rocm::kHeadDim) / rocm::kKeyTile;
          const std::size_t key = tile * rocm::kKeyTile + i % rocm::kKeyTile;
          if (key < oldest || key >= first + rows)
            out[i] = excluded;
        }
        return out;
      };
      const auto want = run(fill(Half(0.0F)));
      for (const float excluded : {1.0F, -1.0F, -0.0F, -60000.0F}) {
        const auto got = run(fill(Half(excluded)));
        std::size_t differ = 0;
        for (std::size_t i = 0; i < got.size(); ++i)
          differ += std::memcmp(&got[i], &want[i], sizeof(float)) != 0;
        if (differ != 0)
          std::fprintf(stderr,
                       "%u rows at %u, excluded values %g: %zu of %zu differ\n",
                       rows, first, double{excluded}, differ, got.size());
        CHECK(differ == 0);
      }
    }
  }
  return 0;
}
