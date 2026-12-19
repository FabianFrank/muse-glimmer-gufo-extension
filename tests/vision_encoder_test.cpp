// Compares the GPU image encoder with the CPU reference on a tiny model.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "check.hpp"
#include "tiny_model.hpp"
#include "vision/encoder.hpp"
#include "vision/reference.hpp"

using namespace gufo::models::muse_glimmer;
using namespace gufo::models::muse_glimmer::vision;

namespace {

/// Root mean square of the difference over that of `want`.
double Error(std::span<const float> got, std::span<const float> want) {
  CHECK(got.size() == want.size() && !want.empty());
  double difference = 0.0;
  double size = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    CHECK(std::isfinite(got[i]));
    difference += std::pow(double{got[i]} - want[i], 2);
    size += double{want[i]} * want[i];
  }
  return std::sqrt(difference / size);
}

gufo::core::Image Noise(std::uint32_t tokens_across,
                        std::uint32_t tokens_down) {
  std::mt19937 random(tokens_across * 100 + tokens_down);
  gufo::core::Image out{tokens_across * 28, tokens_down * 28, {}};
  out.pixels.resize(std::size_t{out.width} * out.height * 3);
  for (std::size_t i = 0; i < out.pixels.size(); ++i)
    out.pixels[i] =
        std::uint8_t((random() & 0x7FU) + i / 3 % out.width * 128 / out.width);
  return out;
}

std::vector<float> Read(const Encoder::Embedding& rows) {
  std::vector<float> out(std::size_t{rows.rows()} * rows.width());
  CHECK(hipMemcpy(out.data(), rows.data(), out.size() * sizeof(float),
                  hipMemcpyDeviceToHost) == hipSuccess);
  return out;
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
    return 77;
  const test::TinyModel tiny({}, true);
  std::string error;
  const auto weights = VisionWeights::Open(tiny.path, &error);
  CHECK(weights);
  Encoder encoder(VisionWeights::Open(tiny.path, &error));
  CHECK(encoder.ResidentBytes() == 0);
  // One token; partial windows; more patches than one pass takes; one long
  // row; and a smaller image after a larger one.
  const std::uint32_t sizes[][2] = {{1, 1},  {5, 3},  {31, 23},
                                    {70, 1}, {1, 33}, {4, 2}};
  for (const auto& size : sizes) {
    const auto image = Noise(size[0], size[1]);
    std::vector<std::vector<float>> want_layers;
    const auto want = ReferenceEncode(*weights, image, &want_layers);
    std::vector<double> errors;
    const auto rows = encoder.Encode(
        image, {.between = {}, .residuals = [&](std::span<const float> got) {
                  errors.push_back(Error(got, want_layers[errors.size()]));
                }});
    CHECK(rows && rows->rows() == size[0] * size[1]);
    const auto got = Read(*rows);
    const double last = Error(got, want);
    std::printf("%u x %u:", size[0], size[1]);
    for (const double e : errors)
      std::printf(" %.2e", e);
    std::printf(" -> %.2e\n", last);
    CHECK(errors.size() == want_layers.size());
    for (const double e : errors)
      CHECK(e < 2e-3);
    CHECK(last < 4e-3);
    // Stopping between layers leaves nothing behind.
    CHECK(!encoder.Encode(image,
                          {.between = [] { return false; }, .residuals = {}}));
    CHECK(Read(*encoder.Encode(image, {})) == got);
  }
  CHECK(encoder.ResidentBytes() > 0);
  std::puts("vision encoder: ok");
  return 0;
}
