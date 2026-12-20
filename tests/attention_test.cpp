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

/// Packed 4-bit global KV cache must produce the exact same bits as binary16
/// INT4-rounded KV cache across single-row, multi-row, and wide-batch paths,
/// including constant/nearly-constant groups, suffix overwrites (rejected
/// drafts), and excluded-value masking.
void TestPackedInt4(std::mt19937& random) {
  constexpr std::uint32_t kPositions = kRing * rocm::kKeyTile;
  constexpr rocm::KeySegments kSplit{16, 32, 64};
  constexpr std::size_t kKvRow = std::size_t{kKvHeads} * rocm::kHeadDim;
  constexpr std::size_t kQRow =
      std::size_t{kKvHeads} * rocm::kShare * rocm::kHeadDim;
  constexpr std::size_t kPackedWords =
      std::size_t{kRing} * kKvHeads * rocm::kKeyTile * rocm::kKvGroups * 4;
  constexpr std::size_t kMetaWords =
      std::size_t{kRing} * kKvHeads * rocm::kKeyTile * rocm::kKvGroups;

  std::normal_distribution<float> normal;
  auto make_floats = [&](std::size_t count, float scale) {
    std::vector<float> out(count);
    for (float& value : out)
      value = scale * normal(random);
    return out;
  };
  std::vector<float> k_raw = make_floats(kPositions * kKvRow, 0.5F);
  std::vector<float> v_raw = make_floats(kPositions * kKvRow, 1.0F);
  // Edge cases in group 0..3: all-zero, constant positive/negative, nearly
  // constant (triggers !isfinite(offset) fallback in QuantizeKv), and large.
  auto set_group = [](std::vector<float>& buf, std::uint32_t pos,
                      std::uint32_t head, std::uint32_t group, auto fn) {
    const std::size_t base =
        (std::size_t{pos} * kKvHeads + head) * rocm::kHeadDim +
        group * rocm::kKvGroup;
    for (std::uint32_t i = 0; i < rocm::kKvGroup; ++i)
      buf[base + i] = fn(i);
  };
  for (const std::uint32_t pos : {0U, 15U, 16U, 69U}) {
    set_group(k_raw, pos, 0, 0, [](std::uint32_t) { return 0.0F; });
    set_group(k_raw, pos, 0, 1, [](std::uint32_t) { return 2.5F; });
    set_group(k_raw, pos, 0, 2,
              [](std::uint32_t i) { return 100.0F + 1e-4F * i; });
    set_group(v_raw, pos, 0, 0, [](std::uint32_t) { return 0.0F; });
    set_group(v_raw, pos, 0, 1, [](std::uint32_t) { return -7.5F; });
    set_group(v_raw, pos, 0, 2,
              [](std::uint32_t i) { return 100.0F + 1e-4F * i; });
    set_group(v_raw, pos, 0, 3,
              [](std::uint32_t i) { return i == 0 ? -50000.0F : 50000.0F; });
  }

  std::vector<std::uint16_t> q_host(kPositions * kQRow);
  for (auto& value : q_host)
    value = Half(normal(random));
  const Device<std::uint16_t> q(q_host);
  const Device<float> gate(std::vector<float>(kPositions * kQRow, 0.0F));
  const Device<float> partials(std::vector<float>(
      rocm::AttentionPartialFloats(kKvHeads, kPositions, kSplit), 0.0F));

  // Prepare both binary16 and packed INT4 caches from the same inputs.
  const Device<std::uint16_t> k_f16(std::vector<std::uint16_t>(kHalf, 0));
  const Device<std::uint16_t> v_f16(std::vector<std::uint16_t>(kHalf, 0));
  const Device<std::uint32_t> k_p4(std::vector<std::uint32_t>(kPackedWords, 0));
  const Device<std::uint32_t> v_p4(std::vector<std::uint32_t>(kPackedWords, 0));
  const Device<std::uint32_t> k_meta(std::vector<std::uint32_t>(kMetaWords, 0));
  const Device<std::uint32_t> v_meta(std::vector<std::uint32_t>(kMetaWords, 0));

  const rocm::KvView f16_view{
      .k = k_f16.data, .v = v_f16.data, .ring_tiles = kRing, .packed = false};
  const rocm::KvView p4_view{.k = reinterpret_cast<std::uint16_t*>(k_p4.data),
                             .v = reinterpret_cast<std::uint16_t*>(v_p4.data),
                             .ring_tiles = kRing,
                             .k_meta = k_meta.data,
                             .v_meta = v_meta.data,
                             .packed = true};

  const auto prepare_both = [&](const std::vector<float>& kh,
                                const std::vector<float>& vh,
                                std::uint32_t first, std::uint32_t rows) {
    const Device<float> kd(kh);
    const Device<float> vd(vh);
    for (const rocm::KvView& view : {f16_view, p4_view}) {
      rocm::PrepareAttention({.q = nullptr,
                              .k = kd.data,
                              .v = vd.data,
                              .q_out = nullptr,
                              .cache = view,
                              .rows = rows,
                              .heads = 0,
                              .kv_heads = kKvHeads,
                              .first_position = first,
                              .eps = 1e-6F,
                              .qk_scale = 1.0F,
                              .q_gain = nullptr,
                              .k_gain = nullptr,
                              .turns = nullptr,
                              .int4_kv = true},
                             nullptr);
    }
  };
  // Initial fill up to 120 (leaving 8 zeroed untouched slots at the tail).
  prepare_both(k_raw, v_raw, 0, 120);
  // Overwrite suffixes spanning mid-tile and tile boundaries (rejected drafts).
  for (const std::uint32_t start : {14U, 70U, 110U}) {
    constexpr std::uint32_t kRewrite = 5;
    prepare_both(make_floats(kRewrite * kKvRow, 0.5F),
                 make_floats(kRewrite * kKvRow, 1.0F), start, kRewrite);
  }

  const auto run = [&](const rocm::KvView& view, std::uint32_t first,
                       std::uint32_t rows) {
    const Device<float> out(std::vector<float>(rows * kQRow, 0.0F));
    rocm::Attention({.q = q.data + first * kQRow,
                     .gate = gate.data,
                     .cache = view,
                     .out = out.data,
                     .partials = partials.data,
                     .rows = rows,
                     .kv_heads = kKvHeads,
                     .first_position = first,
                     .window = 0,
                     .segments = kSplit},
                    nullptr);
    return out.Read();
  };

  // Compare packed vs binary16 bit-for-bit across 1-row, PartialSharedKernel
  // (3, 8, 16), and WholeKernel (20).
  for (const std::uint32_t rows : {1U, 3U, 8U, 16U, 20U}) {
    for (const std::uint32_t first : {0U, 7U, 14U, 68U, 100U}) {
      if (first + rows > 120)
        continue;
      const auto want = run(f16_view, first, rows);
      const auto got = run(p4_view, first, rows);
      std::size_t differ = 0;
      for (std::size_t i = 0; i < got.size(); ++i)
        differ += std::memcmp(&got[i], &want[i], sizeof(float)) != 0;
      if (differ != 0)
        std::fprintf(stderr, "packed %u rows at %u: %zu of %zu differ\n", rows,
                     first, differ, got.size());
      CHECK(differ == 0);
    }
  }

  // Excluded future V positions in the packed cache must not change a bit.
  auto v_p4_host = v_p4.Read();
  auto v_meta_host = v_meta.Read();
  for (const std::uint32_t rows : {1U, 5U, 16U, 20U}) {
    constexpr std::uint32_t kFirst = 68;
    const auto want = run(p4_view, kFirst, rows);
    for (const float scale : {1000.0F, -1000.0F}) {
      auto vp = v_p4_host;
      auto vm = v_meta_host;
      const std::uint32_t meta_word =
          std::uint32_t{Half(scale)} | (std::uint32_t{Half(10.0F)} << 16U);
      for (std::uint32_t pos = kFirst + rows; pos < kPositions; ++pos) {
        const std::size_t tile = pos / rocm::kKeyTile;
        const std::uint32_t slot = pos % rocm::kKeyTile;
        for (std::uint32_t h = 0; h < kKvHeads; ++h) {
          for (std::uint32_t g = 0; g < rocm::kKvGroups; ++g) {
            const std::size_t g_idx =
                ((tile * kKvHeads + h) * rocm::kKeyTile + slot) *
                    rocm::kKvGroups +
                g;
            vm[g_idx] = meta_word;
            for (std::uint32_t w = 0; w < 4; ++w)
              vp[g_idx * 4 + w] = 0xFFFFFFFFU;
          }
        }
      }
      const Device<std::uint32_t> vp_dev(vp);
      const Device<std::uint32_t> vm_dev(vm);
      rocm::KvView tainted = p4_view;
      tainted.v = reinterpret_cast<std::uint16_t*>(vp_dev.data);
      tainted.v_meta = vm_dev.data;
      const auto got = run(tainted, kFirst, rows);
      std::size_t differ = 0;
      for (std::size_t i = 0; i < got.size(); ++i)
        differ += std::memcmp(&got[i], &want[i], sizeof(float)) != 0;
      if (differ != 0)
        std::fprintf(stderr,
                     "packed excluded %u rows at %u (scale %g): %zu differ\n",
                     rows, kFirst, double{scale}, differ);
      CHECK(differ == 0);
    }
  }
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
    return 77;
  std::mt19937 random(5);
  TestPackedInt4(random);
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
