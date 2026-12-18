// packed_gemv_test: the GPU projection against the CPU oracle.
// packed_gemv_test bench: its speed on weights that do not fit the caches.
#include "hip/packed_gemv.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string_view>
#include <vector>

#include "check.hpp"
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
  std::vector<float> x(std::size_t{kRows} * k);
  for (auto& value : x)
    value = normal(random);

  const Buffer<std::uint32_t> d_codes(codes);
  const Buffer<std::uint16_t> d_scale(scale), d_offset(offset);
  const Buffer<float> d_x(x);
  const rocm::DeviceMatrix w{m, k, d_codes.data, d_scale.data, d_offset.data};
  const Activations q(kRows, k);
  rocm::QuantizeActivationRows(d_x.data, q.view(), kRows, k, nullptr);
  const Buffer<float> d_y(std::size_t{kRows} * m);
  CHECK(rocm::LaunchPackedGemv(w, q.view(), d_y.data, kRows, nullptr));
  const auto y = d_y.Read();

  // Against the oracle, relative to the size of the summed products.
  const PackedMatrix host{m, k,
                          reinterpret_cast<const std::uint8_t*>(codes.data()),
                          reinterpret_cast<const std::uint8_t*>(scale.data()),
                          reinterpret_cast<const std::uint8_t*>(offset.data())};
  for (std::uint32_t t = 0; t < kRows; ++t)
    QuantizeActivations(std::span(x).subspan(std::size_t{t} * k, k));
  std::vector<float> weights(k);
  double worst = 0.0;
  for (std::uint32_t row = 0; row < m; ++row) {
    DecodeRow(host, row, weights.data());
    for (std::uint32_t t = 0; t < kRows; ++t) {
      double sum = 0.0;
      double size = 0.0;
      for (std::uint32_t i = 0; i < k; ++i) {
        const double term = double{weights[i]} * x[std::size_t{t} * k + i];
        sum += term;
        size += std::fabs(term);
      }
      worst =
          std::max(worst, std::fabs(sum - y[std::size_t{t} * m + row]) / size);
    }
  }
  std::printf("%u x %u: largest relative error %.2e\n", m, k, worst);
  CHECK(worst < 1e-6);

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

}  // namespace

int main(int argc, char** argv) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
    return 77;
  if (argc > 1 && std::string_view(argv[1]) == "bench") {
    Bench();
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
