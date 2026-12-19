#include "hip/executor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "check.hpp"
#include "reference.hpp"
#include "tiny_model.hpp"

using namespace gufo::models::muse_glimmer;

namespace {

constexpr std::size_t kVocab = 16;

double Worst(std::span<const float> a, std::span<const float> b) {
  CHECK(a.size() == b.size());
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    CHECK(std::isfinite(a[i]));
    worst = std::max(worst, std::fabs(double{a[i]} - b[i]));
  }
  return worst;
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
    return 77;
  const test::TinyModel files;
  std::string error;
  const auto weights = ModelWeights::Open(files.path, &error);
  CHECK(weights);
  const auto model = rocm::DeviceModel::Upload(*weights, &error);
  CHECK(model);

  // Long enough to wrap the sliding layers' ring (96 positions) several times
  // and to merge three attention partials.
  std::vector<std::int32_t> tokens(600);
  for (std::size_t i = 0; i < tokens.size(); ++i)
    tokens[i] = static_cast<std::int32_t>((i * i + i / 3) % kVocab);
  const auto expected = ReferenceLogits(*weights, tokens, {});

  constexpr std::uint32_t kContext = 640;
  rocm::Executor executor(*model, 40, 40, kContext);
  const auto run = [&](rocm::KvCache& cache, std::uint32_t from,
                       std::uint32_t rows) {
    executor.Forward(cache, std::span(tokens).subspan(from, rows), from, rows);
    std::vector<float> logits;
    executor.ReadLogits(&logits);
    const auto best = executor.ReadArgmax();
    for (std::uint32_t r = 0; r < rows; ++r) {
      const auto row = std::span(logits).subspan(r * kVocab, kVocab);
      CHECK(best[r] == std::ranges::max_element(row) - row.begin());
    }
    return logits;
  };

  // One token at a time: the arithmetic every small batch must repeat.
  const auto one = executor.CreateCache(kContext, &error);
  CHECK(one);
  std::vector<float> decoded;
  for (std::uint32_t t = 0; t < tokens.size(); ++t) {
    const auto row = run(*one, t, 1);
    decoded.insert(decoded.end(), row.begin(), row.end());
  }
  const double decode_error = Worst(decoded, expected);

  // Prefill, then batches that cross key tiles and the sliding window.
  const auto mixed = executor.CreateCache(kContext, &error);
  CHECK(mixed);
  CHECK(mixed->layers[0].ring_tiles * rocm::kKeyTile < tokens.size() / 4);
  std::vector<float> prefill;
  for (std::uint32_t t = 0; t < tokens.size(); t += 40) {
    const auto rows = run(*mixed, t, 40);
    prefill.insert(prefill.end(), rows.begin(), rows.end());
  }
  const double prefill_error = Worst(prefill, expected);
  std::printf("largest logit error: decode %.2e, prefill %.2e\n", decode_error,
              prefill_error);
  CHECK(decode_error < 0.05 && prefill_error < 0.05);

  std::mt19937 random(3);
  for (const std::uint32_t rows : {1U, 2U, 3U, 5U, 7U, 8U, 13U, 16U}) {
    const auto cache = executor.CreateCache(kContext, &error);
    CHECK(cache);
    // Whatever slots hold before they are written must not change a bit.
    std::vector<std::uint16_t> noise(cache->bytes / 2);
    for (auto& value : noise) {
      const auto bits = random();
      value = static_cast<std::uint16_t>((bits & 0x83FFU) | ((bits >> 16) % 31)
                                                                << 10U);
    }
    CHECK(hipMemcpy(cache->allocation, noise.data(), cache->bytes,
                    hipMemcpyHostToDevice) == hipSuccess);
    for (std::uint32_t t = 0; t < tokens.size(); t += rows) {
      const auto count =
          std::min(rows, static_cast<std::uint32_t>(tokens.size()) - t);
      const auto got = run(*cache, t, count);
      CHECK(std::memcmp(got.data(), &decoded[t * kVocab],
                        got.size() * sizeof(float)) == 0);
    }
    // Going back by up to max_rows needs nothing but evaluating again.
    const auto again = run(*cache, 565, 4);
    CHECK(std::memcmp(again.data(), &decoded[565 * kVocab],
                      again.size() * sizeof(float)) == 0);
  }
  return 0;
}
