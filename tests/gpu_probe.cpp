// gpu_probe MODEL_DIR TOKENS check  the GPU's logits against the oracle's
// gpu_probe MODEL_DIR TOKENS bench  prefill and decode speed
// gpu_probe MODEL_DIR TOKENS logits FIRST PREFILL DECODE
//   writes the logits from position FIRST on as FP32 [rows][vocab], evaluated
//   in prompt passes and as in decoding; see tools/compare_text.py
// TOKENS is a text file of token ids; bench repeats them as needed.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include "hip/executor.hpp"
#include "reference.hpp"

namespace {

using namespace gufo::models::muse_glimmer;
using Clock = std::chrono::steady_clock;

double Since(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

std::vector<double> LogSoftmax(std::span<const float> logits) {
  const double top = *std::ranges::max_element(logits);
  double sum = 0.0;
  for (const float value : logits)
    sum += std::exp(value - top);
  std::vector<double> out;
  for (const float value : logits)
    out.push_back(value - top - std::log(sum));
  return out;
}

void Compare(const char* name, std::span<const float> got,
             std::span<const float> want, std::size_t vocab) {
  double total = 0.0;
  double worst = 0.0;
  std::size_t same = 0;
  const std::size_t rows = want.size() / vocab;
  for (std::size_t r = 0; r < rows; ++r) {
    const auto p = LogSoftmax(want.subspan(r * vocab, vocab));
    const auto q = LogSoftmax(got.subspan(r * vocab, vocab));
    double kl = 0.0;
    for (std::size_t i = 0; i < vocab; ++i)
      kl += std::exp(p[i]) * (p[i] - q[i]);
    total += kl;
    worst = std::max(worst, kl);
    same += std::ranges::max_element(p) - p.begin() ==
            std::ranges::max_element(q) - q.begin();
  }
  std::printf("%-8s top-1 %zu/%zu  KL mean %.2e max %.2e\n", name, same, rows,
              total / static_cast<double>(rows), worst);
}

using Residuals = std::vector<std::vector<float>>;

/// Relative RMS distance of the residual rows after some layers.
void CompareLayers(const char* name, const Residuals& got,
                   const Residuals& want) {
  std::printf("%-8s residual error by layer:", name);
  for (std::size_t l = 0; l < want.size(); ++l) {
    if (l >= 4 && l % 8 != 7 && l + 1 != want.size())
      continue;
    double error = 0.0;
    double size = 0.0;
    for (std::size_t i = 0; i < want[l].size(); ++i) {
      error += std::pow(double{got[l][i]} - want[l][i], 2);
      size += std::pow(double{want[l][i]}, 2);
    }
    std::printf(" %zu:%.1e", l, std::sqrt(error / size));
  }
  std::printf("\n");
}

void CheckLogits(const ModelWeights& weights, const rocm::DeviceModel& model,
                 std::span<const std::int32_t> tokens) {
  const auto rows = static_cast<std::uint32_t>(tokens.size());
  const std::size_t vocab = weights.config.vocab_size;
  Residuals want_layers;
  const auto want =
      ReferenceLogits(weights, tokens, {.residuals = &want_layers});
  rocm::Executor executor(model, std::max(rows, 17U), rows, rows);
  std::string error;
  const auto cache = executor.CreateCache(rows, &error);
  if (!cache)
    throw std::runtime_error(error);
  Residuals layers;
  executor.SetTap([&](std::uint32_t layer, const float* x, std::uint32_t count,
                      hipStream_t stream) {
    const std::size_t size = std::size_t{count} * weights.config.hidden_size;
    std::vector<float> host(size);
    if (hipStreamSynchronize(stream) != hipSuccess ||
        hipMemcpy(host.data(), x, size * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess)
      throw std::runtime_error("reading residual rows");
    if (layers.size() <= layer)
      layers.resize(layer + 1);
    layers[layer].insert(layers[layer].end(), host.begin(), host.end());
  });
  std::vector<float> logits;
  executor.Forward(*cache, tokens, 0, rows);
  executor.ReadLogits(&logits);
  Compare("prefill", logits, want, vocab);
  CompareLayers("prefill", layers, want_layers);
  layers.clear();
  std::vector<float> decoded;
  if (rows > 1024) {
    // Long inputs check the sliding window; the controls would take minutes.
    constexpr std::uint32_t kLast = 64;
    executor.SetTap({});
    for (std::uint32_t t = rows - kLast; t < rows; ++t) {
      executor.Forward(*cache, tokens.subspan(t, 1), t, 1);
      executor.ReadLogits(&logits);
      decoded.insert(decoded.end(), logits.begin(), logits.end());
    }
    Compare("decode", decoded, std::span(want).last(kLast * vocab), vocab);
    return;
  }
  for (std::uint32_t t = 0; t < rows; ++t) {
    executor.Forward(*cache, tokens.subspan(t, 1), t, 1);
    executor.ReadLogits(&logits);
    decoded.insert(decoded.end(), logits.begin(), logits.end());
  }
  Compare("decode", decoded, want, vocab);
  CompareLayers("decode", layers, want_layers);
  // Controls: the oracle with the GPU's binary16 attention operands, and
  // without the trained rounding.
  layers.clear();
  const auto half = ReferenceLogits(
      weights, tokens, {.half_attention = true, .residuals = &layers});
  Compare("half", half, want, vocab);
  CompareLayers("half", layers, want_layers);
  layers.clear();
  const auto plain = ReferenceLogits(weights, tokens,
                                     {.int8_activations = false,
                                      .int4_global_kv = false,
                                      .residuals = &layers});
  Compare("float", plain, want, vocab);
  CompareLayers("float", layers, want_layers);
  std::printf("against the float oracle:\n");
  Compare("decode", decoded, plain, vocab);
  Compare("half", half, plain, vocab);
}

void Bench(const rocm::DeviceModel& model, std::vector<std::int32_t> tokens) {
  constexpr std::uint32_t kChunk = 2048;
  constexpr std::uint32_t kDepth = 32768;
  const std::size_t given = tokens.size();
  while (tokens.size() < kDepth + kChunk)
    tokens.push_back(tokens[tokens.size() % given]);
  rocm::Executor executor(model, kChunk, 16, kDepth + 2 * kChunk);
  std::string error;
  const auto cache = executor.CreateCache(kDepth + 2 * kChunk, &error);
  if (!cache)
    throw std::runtime_error(error);
  std::printf("weights %.2f GB, cache %.2f GB\n", double(model.bytes) / 1e9,
              double(cache->bytes) / 1e9);
  const auto run = [&](std::uint32_t at, std::uint32_t rows) {
    const auto start = Clock::now();
    executor.Forward(*cache, std::span(tokens).subspan(at, rows), at, 1);
    (void)executor.ReadArgmax();
    return Since(start);
  };
  run(0, kChunk);
  for (std::uint32_t at = 0; at <= kDepth; at += kChunk) {
    const double prefill = run(at, kChunk);
    if (at != 0 && at != kDepth / 2 && at != kDepth)
      continue;
    std::printf("depth %5u: prefill %.1f tok/s;", at, kChunk / prefill);
    for (const std::uint32_t rows : {1U, 2U, 4U, 8U, 16U}) {
      std::vector<double> times;
      for (int i = 0; i < 12; ++i)
        times.push_back(run(at + 64, rows));
      std::ranges::sort(times);
      std::printf("  %u: %.1f ms", rows, times[times.size() / 2] * 1e3);
      if (rows == 1)
        std::printf(" (%.2f tok/s)", 1.0 / times[times.size() / 2]);
    }
    std::printf("\n");
  }
}

void WriteLogits(const rocm::DeviceModel& model,
                 std::span<const std::int32_t> tokens, std::uint32_t first,
                 const char* prefill, const char* decode) {
  constexpr std::uint32_t kPass = 2048;
  const auto rows = static_cast<std::uint32_t>(tokens.size());
  if (first >= rows)
    throw std::runtime_error("FIRST is past the last token");
  rocm::Executor executor(model, kPass, kPass, rows);
  std::vector<float> logits;
  const auto run = [&](const char* path, std::uint32_t width) {
    std::string error;
    const auto cache = executor.CreateCache(rows, &error);
    if (!cache)
      throw std::runtime_error(error);
    std::ofstream output(path, std::ios::binary);
    for (std::uint32_t at = 0, count = 0; at < rows; at += count) {
      // Passes before FIRST end there, so that only `width` differs after it.
      const bool scored = at >= first;
      count = std::min(scored ? width : kPass, (scored ? rows : first) - at);
      executor.Forward(*cache, tokens.subspan(at, count), at,
                       scored ? count : 1);
      executor.ReadLogits(&logits);
      if (scored)
        output.write(reinterpret_cast<const char*>(logits.data()),
                     std::streamsize(logits.size() * sizeof(float)));
    }
    if (!output.flush())
      throw std::runtime_error(std::string("writing ") + path);
  };
  run(prefill, kPass);
  run(decode, 16);
}

}  // namespace

int main(int argc, char** argv) {
  const std::string_view mode = argc > 3 ? argv[3] : "";
  if (argc != (mode == "logits" ? 7 : 4)) {
    std::fprintf(stderr,
                 "usage: %s MODEL_DIR TOKENS check|bench\n"
                 "       %s MODEL_DIR TOKENS logits FIRST PREFILL DECODE\n",
                 argv[0], argv[0]);
    return 2;
  }
  try {
    std::string error;
    const auto weights = ModelWeights::Open(argv[1], &error);
    const auto start = Clock::now();
    const auto model =
        weights ? rocm::DeviceModel::Upload(*weights, &error) : nullptr;
    if (!model)
      throw std::runtime_error(error);
    std::printf("upload %.1f s\n", Since(start));
    std::ifstream input(argv[2]);
    const std::vector<std::int32_t> tokens{
        std::istream_iterator<std::int32_t>(input), {}};
    if (tokens.empty())
      throw std::runtime_error("no tokens");
    if (mode == "bench")
      Bench(*model, tokens);
    else if (mode == "logits")
      WriteLogits(*model, tokens, std::stoul(argv[4]), argv[5], argv[6]);
    else
      CheckLogits(*weights, *model, tokens);
  } catch (const std::exception& exception) {
    std::fprintf(stderr, "%s\n", exception.what());
    return 1;
  }
  return 0;
}
