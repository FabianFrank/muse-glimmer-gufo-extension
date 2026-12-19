// reference_probe MODEL_DIR TOKENS OUTPUT [float|trained [LAYERS]]
// Writes the oracle's logits for a file of int32 tokens as FP32
// [tokens][vocab]. `float` turns the INT8 activations and INT4 KV off.
// LAYERS receives the rows after each layer, [layers][tokens][hidden].
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include "reference.hpp"

int main(int argc, char** argv) {
  using namespace gufo::models::muse_glimmer;
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s MODEL_DIR TOKENS OUTPUT [float]\n",
                 argv[0]);
    return 2;
  }
  std::string error;
  const auto model = ModelWeights::Open(argv[1], &error);
  if (!model) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }
  std::ifstream input(argv[2]);
  const std::vector<std::int32_t> tokens{
      std::istream_iterator<std::int32_t>(input), {}};
  const bool quantized = argc < 5 || std::string_view(argv[4]) != "float";
  std::vector<std::vector<float>> layers;
  const auto logits =
      ReferenceLogits(*model, tokens,
                      {.int8_activations = quantized,
                       .int4_global_kv = quantized,
                       .residuals = argc > 5 ? &layers : nullptr});
  if (argc > 5) {
    std::ofstream rows(argv[5], std::ios::binary);
    for (const auto& layer : layers)
      rows.write(reinterpret_cast<const char*>(layer.data()),
                 std::streamsize(layer.size() * sizeof(float)));
  }
  std::ofstream output(argv[3], std::ios::binary);
  output.write(reinterpret_cast<const char*>(logits.data()),
               std::streamsize(logits.size() * sizeof(float)));
  return output ? 0 : 1;
}
