// The drafter's GPU kernels against the CPU reference, on tiny random models.
#include "hip/drafter.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "check.hpp"
#include "reference.hpp"
#include "tiny_model.hpp"

using namespace gufo::models::muse_glimmer;

namespace {

/// Candidates may swap places when their logits nearly tie, so scores are
/// compared by token. Returns the largest difference.
double Compare(const rocm::DraftLattice& got, const DraftReference::Block& want,
               bool* same_chain) {
  constexpr std::size_t k = rocm::kCandidates;
  double worst = 0.0;
  std::size_t at[2] = {};
  *same_chain = true;
  for (std::size_t t = 0; t + 1 < rocm::kDraftBlock; ++t) {
    const std::int32_t* a = got.candidates + t * k;
    const std::int32_t* b = &want.candidates[t * k];
    const auto find = [&](std::int32_t token, const std::int32_t* row) {
      const auto i =
          static_cast<std::size_t>(std::find(row, row + k, token) - row);
      CHECK(i < k);
      return i;
    };
    for (std::size_t p = 0; p < k; ++p) {
      const std::size_t q = t == 0 ? p
                                   : find(got.candidates[(t - 1) * k + p],
                                          &want.candidates[(t - 1) * k]);
      for (std::size_t n = 0; n < k; ++n) {
        const float x = got.scores[(t * k + p) * k + n];
        const float y = want.scores[(t * k + q) * k + find(a[n], b)];
        CHECK(std::isfinite(x));
        worst = std::max(worst, std::fabs(double{x} - y));
      }
    }
    const float* x = got.scores + (t * k + at[0]) * k;
    const float* y = &want.scores[(t * k + at[1]) * k];
    at[0] = static_cast<std::size_t>(std::max_element(x, x + k) - x);
    at[1] = static_cast<std::size_t>(std::max_element(y, y + k) - y);
    *same_chain &= a[at[0]] == b[at[1]];
  }
  return worst;
}

/// MultiplyBrain against exact sums, for partial groups and tiles.
void TestMultiplyBrain(std::uint32_t m, std::uint32_t cols,
                       std::uint32_t rows) {
  std::mt19937 random(m + cols + rows);
  std::normal_distribution<float> normal;
  const auto round = [](float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    return static_cast<std::uint16_t>((bits + 0x7FFF + (bits >> 16 & 1)) >> 16);
  };
  const auto widen = [](std::uint16_t bits) {
    return std::bit_cast<float>(std::uint32_t{bits} << 16);
  };
  std::vector<std::uint16_t> matrix(std::size_t{m} * cols), grouped(matrix);
  for (auto& value : matrix)
    value = round(normal(random));
  rocm::GroupRows(reinterpret_cast<const std::uint8_t*>(matrix.data()),
                  reinterpret_cast<std::uint8_t*>(grouped.data()), m,
                  cols / rocm::kBrainUnit, std::size_t{2} * rocm::kBrainUnit);
  const std::size_t outputs = std::size_t{rows + 1} * m;
  std::uint16_t* d_matrix = nullptr;
  float* d_x = nullptr;
  float* d_y = nullptr;
  CHECK(hipHostMalloc(&d_matrix, matrix.size() * 2) == hipSuccess);
  CHECK(hipHostMalloc(&d_x, std::size_t{rows} * cols * 4) == hipSuccess);
  CHECK(hipHostMalloc(&d_y, outputs * 4) == hipSuccess);
  std::ranges::copy(grouped, d_matrix);
  for (std::size_t i = 0; i < std::size_t{rows} * cols; ++i)
    d_x[i] = normal(random);
  std::fill_n(d_y, outputs, 12345.0F);
  rocm::MultiplyBrain(d_matrix, m, d_x, d_y, rows, cols, nullptr);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  double worst = 0.0;
  for (std::size_t t = 0; t < rows; ++t) {
    for (std::size_t r = 0; r < m; ++r) {
      double sum = 0.0;
      double size = 0.0;
      for (std::size_t i = 0; i < cols; ++i) {
        const double term = double{widen(matrix[r * cols + i])} *
                            widen(round(d_x[t * cols + i]));
        sum += term;
        size += std::fabs(term);
      }
      worst = std::max(worst, std::fabs(sum - d_y[t * m + r]) / size);
    }
  }
  std::printf("bfloat16 %u x %u, %u rows: largest relative error %.2e\n", m,
              cols, rows, worst);
  // The matrix core's own sums are this coarse: about 1e-6 of the summed
  // sizes at 6,656 columns, without bias.
  CHECK(worst < 4e-6);
  for (std::size_t i = std::size_t{rows} * m; i < outputs; ++i)
    CHECK(d_y[i] == 12345.0F);
  (void)hipHostFree(d_matrix);
  (void)hipHostFree(d_x);
  (void)hipHostFree(d_y);
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
    return 77;
  TestMultiplyBrain(300, 6656, 31);
  TestMultiplyBrain(1664, 576, 16);
  const test::TinyModel files;
  const test::TinyDraft draft_files;
  std::string error;
  const auto weights = ModelWeights::Open(files.path, &error);
  CHECK(weights);
  const auto draft_weights =
      DraftWeights::Open(draft_files.path, weights->config, &error);
  if (!draft_weights)
    std::fprintf(stderr, "%s\n", error.c_str());
  CHECK(draft_weights);
  {
    const test::TinyDraft broken("layers.1.mlp_conv.base_kernel");
    CHECK(!DraftWeights::Open(broken.path, weights->config, &error));
    CHECK(error.find("base_kernel") != std::string::npos);
    CHECK(!DraftWeights::Open(files.path, weights->config, &error));
  }
  const auto model = rocm::DeviceModel::Upload(*weights, &error);
  const auto draft = rocm::DraftModel::Upload(*draft_weights, &error);
  CHECK(model && draft);

  std::vector<std::int32_t> tokens(400);
  for (std::size_t i = 0; i < tokens.size(); ++i)
    tokens[i] = static_cast<std::int32_t>((i * i + i / 3) % 16);
  ReferenceOptions options;
  std::vector<std::vector<float>> residuals;
  options.residuals = &residuals;
  (void)ReferenceLogits(*weights, tokens, options);
  std::vector<float> features;
  for (std::size_t t = 0; t < tokens.size(); ++t) {
    for (const std::uint32_t layer : draft_weights->config.target_layers)
      features.insert(features.end(), &residuals[layer][t * 512],
                      &residuals[layer][t * 512] + 512);
  }
  const DraftReference reference(*weights, *draft_weights, features, true);

  constexpr std::uint32_t kContext = 448;
  rocm::Executor prefill(*model, 40, 1, kContext, draft.get());
  rocm::Executor decode(*model, 16, 16, kContext, draft.get());
  rocm::Drafter drafter(*model, *draft, 3);
  const auto one = prefill.CreateCache(kContext, &error);
  const auto two = prefill.CreateCache(kContext, &error);
  CHECK(one && two);
  const auto feed = [&](rocm::Executor& executor, rocm::KvCache& cache,
                        std::uint32_t from, std::uint32_t to,
                        std::uint32_t step) {
    for (; from < to; from += step)
      executor.Forward(
          cache, std::span(tokens).subspan(from, std::min(step, to - from)),
          from, 0);
    executor.Synchronize();
  };
  double worst = 0.0;
  int chains = 0;
  int compared = 0;
  const auto check = [&](std::size_t request, std::uint32_t position) {
    bool same = false;
    const double error =
        Compare(drafter.Lattice(request),
                reference.Draft(position, tokens[position]), &same);
    std::printf("position %u: score error %.2e%s\n", position, error,
                same ? "" : ", another best chain");
    worst = std::max(worst, error);
    chains += same ? 1 : 0;
    ++compared;
  };
  // Inside the window, past it, and after the ring wrapped; with the context
  // from prefill and from small forwards, after blocks that were abandoned.
  std::uint32_t done = 0;
  for (const std::uint32_t position : {1U, 17U, 39U, 47U, 160U, 333U}) {
    feed(prefill, *one, done, position, 40);
    feed(decode, *two, done, position, 5);
    done = position;
    const rocm::Drafter::Request requests[] = {
        {one.get(), position, tokens[position]},
        {two.get(), position, tokens[position]}};
    drafter.Draft(requests);
    check(0, position);
    check(1, position);
    drafter.Draft(std::span(requests).last(1));
    check(0, position);
  }
  std::printf("largest score error %.2e; %d of %d best chains equal\n", worst,
              chains, compared);
  // Scores are around 10. A position with almost no context rests on few INT8
  // codes, which rounding may move.
  CHECK(worst < 0.25 && chains * 10 >= compared * 9);
  return 0;
}
