// vision_probe MODEL_DIR IMAGE cpu|gpu OUTPUT_PREFIX
// Prepares an image file and encodes it. Writes PREFIX.rgb, the resized
// pixels; PREFIX.rows, the FP32 rows [tokens][hidden]; and PREFIX.layers, the
// FP32 patches' rows before the first layer and after each. Prints the sizes.
// vision_probe MODEL_DIR IMAGE time [REPEATS]
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include "vision/encoder.hpp"
#include "vision/prompt.hpp"
#include "vision/reference.hpp"

int main(int argc, char** argv) {
  using namespace gufo::models::muse_glimmer::vision;
  using Clock = std::chrono::steady_clock;
  if (argc < 4) {
    std::fprintf(stderr,
                 "usage: %s MODEL_DIR IMAGE cpu|gpu PREFIX\n"
                 "       %s MODEL_DIR IMAGE time [REPEATS]\n",
                 argv[0], argv[0]);
    return 2;
  }
  const std::string_view mode = argv[3];
  std::string error;
  auto weights = VisionWeights::Open(argv[1], &error);
  if (!weights) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }
  std::ifstream file(argv[2], std::ios::binary);
  const std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>(file),
                                        {}};
  const auto ms = [](Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start)
        .count();
  };
  auto start = Clock::now();
  const auto image = PrepareImage(bytes, weights->config);
  std::printf("%u x %u pixels, %u tokens, prepared in %.1f ms\n",
              image->pixels.width, image->pixels.height, image->tokens,
              ms(start));
  if (mode == "time") {
    Encoder encoder(std::move(weights));
    for (int i = 0; i < (argc > 4 ? std::atoi(argv[4]) : 3); ++i) {
      start = Clock::now();
      (void)encoder.Encode(image->pixels, {});
      std::printf("encoded in %.1f ms, %.2f GiB held\n", ms(start),
                  double(encoder.ResidentBytes()) / (1U << 30U));
    }
    return 0;
  }
  if (argc < 5)
    return 2;
  const std::string prefix = argv[4];
  const auto write = [&](const char* suffix, const void* data,
                         std::size_t size) {
    std::ofstream(prefix + suffix, std::ios::binary)
        .write(static_cast<const char*>(data), std::streamsize(size));
  };
  std::vector<std::vector<float>> layers;
  std::vector<float> rows;
  if (mode == "cpu") {
    rows = ReferenceEncode(*weights, image->pixels, &layers);
  } else {
    Encoder encoder(std::move(weights));
    const auto out = encoder.Encode(
        image->pixels,
        {.between = {}, .residuals = [&](std::span<const float> patches) {
           layers.emplace_back(patches.begin(), patches.end());
         }});
    rows.resize(std::size_t{out->rows()} * out->width());
    if (hipMemcpy(rows.data(), out->data(), rows.size() * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess)
      return 1;
  }
  write(".rgb", image->pixels.pixels.data(), image->pixels.pixels.size());
  write(".rows", rows.data(), rows.size() * sizeof(float));
  std::ofstream all(prefix + ".layers", std::ios::binary);
  for (const auto& layer : layers)
    all.write(reinterpret_cast<const char*>(layer.data()),
              std::streamsize(layer.size() * sizeof(float)));
  return 0;
}
