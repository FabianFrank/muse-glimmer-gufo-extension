// projection_test: the GPU projections against the CPU oracle.
// projection_test bench: their speed on weights that do not fit the caches.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string_view>
#include <utility>
#include <vector>

#include "check.hpp"
#include "hip/packed_gemm.hpp"
#include "hip/packed_gemv.hpp"
#include "reference.hpp"

using namespace gufo::models::muse_glimmer;

namespace {

template<typename T>
struct Buffer {
  explicit Buffer(std::size_t n) : size(n) {
    CHECK(hipMalloc(reinterpret_cast<void**>(&data), n * sizeof(T)) ==
          hipSuccess);
  }
  explicit Buffer(const std::vector<T>& host) : Buffer(host.size()) {
    CHECK(hipMemcpy(data, host.data(), size * sizeof(T),
                    hipMemcpyHostToDevice) == hipSuccess);
  }
  ~Buffer() { (void)hipFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  [[nodiscard]] std::vector<T> Read() const {
    std::vector<T> host(size);
    CHECK(hipMemcpy(host.data(), data, size * sizeof(T),
                    hipMemcpyDeviceToHost) == hipSuccess);
    return host;
  }
  T* data{nullptr};
  std::size_t size;
};

struct Activations {
  Activations(std::uint32_t rows, std::uint32_t cols)
      : codes(std::size_t{rows} * cols / 4),
        sums(std::size_t{rows} * cols / 256),
        scale(rows) {}
  [[nodiscard]] rocm::DeviceActivations view() const {
    return {codes.data, sums.data, scale.data};
  }
  Buffer<std::uint32_t> codes;
  Buffer<float> sums, scale;
};

void TestShape(std::uint32_t m, std::uint32_t k) {
  constexpr std::uint32_t kRows = rocm::kMaxGemvRows;
  constexpr std::uint32_t kBatch = 131;  // one full and one partial tile
  std::mt19937 random(m * 31 + k);
  std::normal_distribution<float> normal;
  std::vector<std::uint32_t> codes(std::size_t{m} * k / 8);
  std::vector<std::uint16_t> scale(std::size_t{m} * k / 256), offset(scale);
  for (auto& word : codes)
    word = std::uint32_t(random());
  for (std::size_t i = 0; i < scale.size(); ++i) {
    scale[i] = std::uint16_t(0x1800 + random() % 0x800);
    offset[i] = std::uint16_t(0xC700 + random() % 0x100);
  }
  std::vector<float> x(std::size_t{kBatch} * k);
  for (auto& value : x)
    value = normal(random);

  const Buffer<std::uint32_t> d_codes(codes);
  const Buffer<std::uint16_t> d_scale(scale), d_offset(offset);
  const Buffer<float> d_x(x);
  const rocm::DeviceMatrix w{m, k, d_codes.data, d_scale.data, d_offset.data};
  const Activations q(kBatch, k);
  rocm::QuantizeActivationRows(d_x.data, q.view(), kBatch, k, nullptr);
  const Buffer<float> d_y(std::size_t{kRows} * m);
  CHECK(rocm::LaunchPackedGemv(w, q.view(), d_y.data, kRows, nullptr));
  const auto y = d_y.Read();
  // Guard values behind the batch catch stores of the padded tiles.
  const Buffer<float> d_wide(
      std::vector<float>(std::size_t{kBatch + 1} * m, 12345.0F));
  CHECK(rocm::LaunchPackedGemm(w, q.view(), d_wide.data, kBatch, nullptr));
  const auto wide = d_wide.Read();
  for (std::uint32_t row = 0; row < m; ++row)
    CHECK(wide[std::size_t{kBatch} * m + row] == 12345.0F);

  // Against the oracle, relative to the size of the summed products.
  const PackedMatrix host{m, k,
                          reinterpret_cast<const std::uint8_t*>(codes.data()),
                          reinterpret_cast<const std::uint8_t*>(scale.data()),
                          reinterpret_cast<const std::uint8_t*>(offset.data())};
  for (std::uint32_t t = 0; t < kBatch; ++t)
    QuantizeActivations(std::span(x).subspan(std::size_t{t} * k, k));
  std::vector<float> weights(k);
  double worst = 0.0;
  double worst_wide = 0.0;
  for (std::uint32_t row = 0; row < m; ++row) {
    DecodeRow(host, row, weights.data());
    for (std::uint32_t t = 0; t < kBatch; ++t) {
      double sum = 0.0;
      double size = 0.0;
      for (std::uint32_t i = 0; i < k; ++i) {
        const double term = double{weights[i]} * x[std::size_t{t} * k + i];
        sum += term;
        size += std::fabs(term);
      }
      const std::size_t at = std::size_t{t} * m + row;
      if (t < kRows)
        worst = std::max(worst, std::fabs(sum - y[at]) / size);
      worst_wide = std::max(worst_wide, std::fabs(sum - wide[at]) / size);
    }
  }
  std::printf("%u x %u: largest relative error %.2e, prefill %.2e\n", m, k,
              worst, worst_wide);
  CHECK(worst < 1e-6 && worst_wide < 1e-6);

  // Every width gives a row the same bits.
  for (std::uint32_t rows = 1; rows < kRows; ++rows) {
    const Buffer<float> part(std::size_t{rows} * m);
    CHECK(rocm::LaunchPackedGemv(w, q.view(), part.data, rows, nullptr));
    const auto got = part.Read();
    CHECK(std::memcmp(got.data(), y.data(), got.size() * sizeof(float)) == 0);
  }
}

/// Every projection of the 30B text model once, on uninitialized copies.
void Bench() {
  struct Shape {
    std::uint32_t m, k, count;
  };
  const std::vector<Shape> shapes{{19968, 6656, 104}, {6656, 19968, 52},
                                  {4096, 6656, 104},  {6656, 4096, 52},
                                  {256, 6656, 104},   {202048, 6656, 1}};
  std::size_t bytes = 0;
  for (const auto& s : shapes)
    bytes += std::size_t{s.count} * s.m * (s.k / 2 + s.k / 64);
  const Buffer<std::uint32_t> pool(bytes / 4);
  CHECK(hipMemset(pool.data, 0x35, bytes) == hipSuccess);
  std::vector<rocm::DeviceMatrix> model;
  std::size_t at = 0;
  for (const auto& s : shapes) {
    for (std::uint32_t i = 0; i < s.count; ++i) {
      const std::size_t codes = std::size_t{s.m} * s.k / 8;
      const std::size_t halves = std::size_t{s.m} * s.k / 256;
      auto* scale = reinterpret_cast<std::uint16_t*>(pool.data + at + codes);
      model.push_back({s.m, s.k, pool.data + at, scale, scale + halves});
      at += codes + halves;
    }
  }
  CHECK(at * 4 == bytes);
  const Buffer<float> x(std::vector<float>(std::size_t{16} * 19968, 0.5F));
  const Activations q(16, 19968);
  const Buffer<float> y(std::size_t{16} * 202048);
  for (const std::uint32_t rows : {1U, 2U, 4U, 8U, 16U}) {
    double best = 1e9;
    for (int run = 0; run < 4; ++run) {
      CHECK(hipDeviceSynchronize() == hipSuccess);
      const auto start = std::chrono::steady_clock::now();
      for (const auto& w : model) {
        rocm::QuantizeActivationRows(x.data, q.view(), rows, w.cols, nullptr);
        CHECK(rocm::LaunchPackedGemv(w, q.view(), y.data, rows, nullptr));
      }
      CHECK(hipDeviceSynchronize() == hipSuccess);
      const std::chrono::duration<double> took =
          std::chrono::steady_clock::now() - start;
      if (run > 0)
        best = std::min(best, took.count());
    }
    std::printf("%2u rows: %.1f ms per pass, %.1f GB/s of weights\n", rows,
                best * 1e3, double(bytes) / best / 1e9);
  }
}

/// Prefill shapes at one chunk, over distinct copies of the weights.
void BenchPrefill() {
  constexpr std::uint32_t kBatch = 2048;
  constexpr std::uint32_t kCopies = 4;
  const Buffer<float> x(std::vector<float>(std::size_t{kBatch} * 19968, 0.5F));
  const Activations q(kBatch, 19968);
  const Buffer<float> y(std::size_t{kBatch} * 19968);
  const std::pair<std::uint32_t, std::uint32_t> shapes[] = {
      {19968, 6656}, {6656, 19968}, {4096, 6656}, {6656, 4096}, {256, 6656}};
  for (const auto& [m, k] : shapes) {
    const std::size_t codes = std::size_t{m} * k / 8;
    const std::size_t halves = std::size_t{m} * k / 256;
    const Buffer<std::uint32_t> pool((codes + halves) * kCopies);
    CHECK(hipMemset(pool.data, 0x35, pool.size * 4) == hipSuccess);
    const auto time = [&](const auto& run) {
      double best = 1e9;
      for (int i = 0; i < 4; ++i) {
        CHECK(hipDeviceSynchronize() == hipSuccess);
        const auto start = std::chrono::steady_clock::now();
        for (std::uint32_t c = 0; c < kCopies; ++c)
          run(c);
        CHECK(hipDeviceSynchronize() == hipSuccess);
        const std::chrono::duration<double> took =
            std::chrono::steady_clock::now() - start;
        if (i > 0)
          best = std::min(best, took.count() / kCopies);
      }
      return best;
    };
    std::printf("%5u x %5u: quantize %.2f ms; sweep", m, k,
                1e3 * time([&](std::uint32_t) {
                  rocm::QuantizeActivationRows(x.data, q.view(), kBatch, k,
                                               nullptr);
                }));
    for (const std::uint32_t sweep : {1U, 2U, 4U, 8U, 16U}) {
      const double took = time([&](std::uint32_t c) {
        const std::uint32_t* at = pool.data + (codes + halves) * c;
        const auto* scale = reinterpret_cast<const std::uint16_t*>(at + codes);
        CHECK(rocm::LaunchPackedGemm({m, k, at, scale, scale + halves},
                                     q.view(), y.data, kBatch, nullptr, sweep));
      });
      std::printf("  %u: %.2f ms (%.1f TFLOP/s)", sweep, took * 1e3,
                  2.0 * m * k * kBatch / took / 1e12);
    }
    std::printf("\n");
  }
}

}  // namespace

int main(int argc, char** argv) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
    return 77;
  if (argc > 1 && std::string_view(argv[1]) == "bench") {
    Bench();
    return 0;
  }
  if (argc > 1 && std::string_view(argv[1]) == "bench-prefill") {
    BenchPrefill();
    return 0;
  }
  TestShape(256, 6656);
  TestShape(517, 6656);
  TestShape(300, 19968);
  TestShape(512, 4096);
  CHECK(!rocm::LaunchPackedGemv({.rows = 8, .cols = 256}, {}, nullptr, 1,
                                nullptr));
  return 0;
}
