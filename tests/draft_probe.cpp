// draft_probe MODEL_DIR DRAFT_DIR reference POSITIONS PROMPT...
//   How many of the next tokens of the target's own greedy reply the drafter's
//   best chain predicts, computed by the CPU oracle with and without INT8
//   activations, and the GPU.
// draft_probe MODEL_DIR DRAFT_DIR bench
//   Times the target's forwards, with the drafter's context, and the blocks.
// draft_probe MODEL_DIR DRAFT_DIR trace DEPTH
//   For a kernel trace: after the context, two prompt passes, then 16 forwards
//   of one token, of 8, 16 and 32, and 16 drafts, with pauses between them.
// draft_probe MODEL_DIR DRAFT_DIR exact PROMPT...
//   Whether forwards of several tokens give the bits of one token at a time.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "chat_template.hpp"
#include "hip/drafter.hpp"
#include "hip/executor.hpp"
#include "reference.hpp"
#include "tokenizer.hpp"

namespace {

using namespace gufo::models::muse_glimmer;

constexpr std::uint32_t kReply = 320;

struct Text {
  std::vector<std::int32_t> tokens;
  std::size_t prompt{0};        ///< Tokens before the reply.
  std::vector<float> features;  ///< The drafter's input for every token.
};

/// A chat prompt and the target's greedy reply, without reasoning.
Text Reply(const rocm::DeviceModel& model, const Tokenizer& tokenizer,
           const std::string& prompt) {
  const std::vector<gufo::ext::ChatMessage> messages{
      {gufo::ext::ChatRole::kUser, prompt}};
  const auto ids = tokenizer.Encode(
      RenderChat(messages, {},
                 {.reasoning_strength = 8, .answer_directly = true})
          .text);
  Text out{.tokens = {ids.begin(), ids.end()}, .prompt = ids.size()};
  const auto size = static_cast<std::uint32_t>(ids.size());
  rocm::Executor executor(model, size, 1, size + kReply);
  std::string error;
  const auto cache = executor.CreateCache(size + kReply, &error);
  if (!cache)
    throw std::runtime_error(error);
  executor.Forward(*cache, out.tokens, 0, 1);
  const auto end = static_cast<std::int32_t>(*tokenizer.FindSpecial("<|eot|>"));
  for (std::uint32_t at = size; at < size + kReply; ++at) {
    out.tokens.push_back(executor.ReadArgmax().front());
    if (out.tokens.back() == end)
      break;
    executor.Forward(*cache, std::span(out.tokens).last(1), at, 1);
  }
  return out;
}

void AddFeatures(const rocm::DeviceModel& model, const DraftConfig& draft,
                 Text* text) {
  Text& out = *text;
  const auto rows = static_cast<std::uint32_t>(out.tokens.size());
  const std::size_t hidden = draft.hidden_size;
  const std::size_t taps = draft.target_layers.size();
  out.features.resize(rows * taps * hidden);
  rocm::Executor executor(model, rows, 1, rows);
  std::string error;
  const auto cache = executor.CreateCache(rows, &error);
  if (!cache)
    throw std::runtime_error(error);
  executor.SetTap([&](std::uint32_t layer, const float* x, std::uint32_t count,
                      hipStream_t stream) {
    const auto found = std::ranges::find(draft.target_layers, layer);
    if (found == draft.target_layers.end())
      return;
    const auto at =
        static_cast<std::size_t>(found - draft.target_layers.begin());
    std::vector<float> host(count * hidden);
    if (hipStreamSynchronize(stream) != hipSuccess ||
        hipMemcpy(host.data(), x, host.size() * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess)
      throw std::runtime_error("reading features");
    for (std::size_t r = 0; r < count; ++r)
      std::copy_n(&host[r * hidden], hidden,
                  &out.features[(r * taps + at) * hidden]);
  });
  executor.Forward(*cache, out.tokens, 0, 1);
  executor.Synchronize();
}

using Clock = std::chrono::steady_clock;

/// Median milliseconds of `run`.
template<class Run>
double Time(const Run& run) {
  std::vector<double> times;
  for (int i = 0; i < 9; ++i) {
    const auto start = Clock::now();
    run();
    times.push_back(
        std::chrono::duration<double, std::milli>(Clock::now() - start)
            .count());
  }
  std::ranges::sort(times);
  return times[times.size() / 2];
}

void Bench(const rocm::DeviceModel& model, const rocm::DraftModel& draft) {
  constexpr std::uint32_t kPass = 2048;
  constexpr std::uint32_t kContext = 32768 + 2 * kPass;
  rocm::Executor prefill(model, kPass, 1, kContext, &draft);
  rocm::Executor decode(model, 32, 32, kContext, &draft);
  rocm::Executor plain(model, 16, 16, kContext);
  rocm::Drafter drafter(model, draft, 8);
  std::string error;
  std::vector<std::unique_ptr<rocm::KvCache>> caches;
  for (int i = 0; i < 8; ++i) {
    caches.push_back(prefill.CreateCache(kContext, &error));
    if (!caches.back())
      throw std::runtime_error(error);
  }
  std::vector<std::int32_t> tokens(kPass);
  for (std::size_t i = 0; i < tokens.size(); ++i)
    tokens[i] = static_cast<std::int32_t>(1000 + i * 7919 % 100000);
  // The times do not depend on what the caches hold, so nothing fills them up
  // to the depth.
  for (const std::uint32_t at : {0U, 32768U}) {
    const auto start = Clock::now();
    prefill.Forward(*caches[0], tokens, at, 1);
    prefill.Synchronize();
    const double ms =
        std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    const std::uint32_t end = at + kPass;
    std::printf("depth %u: prefill %.0f tok/s\n", end, kPass / ms * 1e3);
    std::printf("  forward ms by rows:");
    for (std::uint32_t rows = 1; rows <= 32; ++rows) {
      // A session has at most 16 of them.
      const std::uint32_t first = std::min(rows, 16U);
      std::vector<rocm::Executor::Run> runs{
          {.cache = caches[0].get(), .rows = first, .first_position = end}};
      if (rows > first)
        runs.push_back({.cache = caches[1].get(),
                        .rows = rows - first,
                        .first_position = end});
      std::printf(" %.1f", Time([&] {
                    (void)decode.Forward(runs, std::span(tokens).first(rows),
                                         rows);
                    (void)decode.ReadArgmax();
                  }));
    }
    std::printf("\n  without the drafter's context, 1 and 16 rows: %.1f %.1f\n",
                Time([&] {
                  plain.Forward(*caches[0], std::span(tokens).first(1), end, 1);
                  (void)plain.ReadArgmax();
                }),
                Time([&] {
                  plain.Forward(*caches[0], std::span(tokens).first(16), end,
                                16);
                  (void)plain.ReadArgmax();
                }));
    std::vector<rocm::Drafter::Request> requests;
    std::printf("  draft ms by blocks:");
    for (const auto& cache : caches) {
      requests.push_back({cache.get(), end, 1000});
      std::printf(" %.1f", Time([&] { drafter.Draft(requests); }));
    }
    std::printf("\n");
  }
}

void Trace(const rocm::DeviceModel& model, const rocm::DraftModel& draft,
           std::uint32_t depth) {
  constexpr std::uint32_t kPass = 2048;
  const std::uint32_t context = depth + 2 * kPass;
  rocm::Executor prefill(model, kPass, 1, context, &draft);
  rocm::Executor decode(model, 32, 32, context, &draft);
  rocm::Drafter drafter(model, draft, 1);
  std::string error;
  const auto cache = prefill.CreateCache(context, &error);
  const auto other = cache ? prefill.CreateCache(context, &error) : nullptr;
  if (!other)
    throw std::runtime_error(error);
  std::vector<std::int32_t> tokens(kPass);
  for (std::size_t i = 0; i < tokens.size(); ++i)
    tokens[i] = static_cast<std::int32_t>(1000 + i * 7919 % 100000);
  const auto pass = [&](std::uint32_t at) {
    prefill.Forward(*cache, tokens, at, 1);
    prefill.Synchronize();
  };
  const auto phase = [](const char* name, int repeats, const auto& run) {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const auto start = Clock::now();
    for (int i = 0; i < repeats; ++i)
      run();
    std::printf("%-8s %.1f ms each\n", name,
                std::chrono::duration<double, std::milli>(Clock::now() - start)
                        .count() /
                    repeats);
  };
  for (std::uint32_t at = 0; at < depth; at += kPass)
    pass(at);
  phase("prefill", 2, [&] { pass(depth); });
  const std::uint32_t end = depth + kPass;
  for (const std::uint32_t rows : {1U, 8U, 16U}) {
    phase(("rows " + std::to_string(rows)).c_str(), 16, [&] {
      decode.Forward(*cache, std::span(tokens).first(rows), end, rows);
      (void)decode.ReadArgmax();
    });
  }
  // Two sessions, since one has at most 16 rows.
  const rocm::Executor::Run runs[] = {
      {.cache = cache.get(), .rows = 16, .first_position = end},
      {.cache = other.get(), .rows = 16, .first_position = end}};
  phase("rows 32", 16, [&] {
    (void)decode.Forward(runs, std::span(tokens).first(32), 32);
    (void)decode.ReadArgmax();
  });
  const rocm::Drafter::Request request{cache.get(), end, 1000};
  phase("draft", 16, [&] { drafter.Draft(std::span(&request, 1)); });
}

void Exact(const rocm::DeviceModel& model, const rocm::DraftModel& draft,
           const Text& text) {
  const auto prompt = static_cast<std::uint32_t>(text.prompt);
  const std::uint32_t count =
      std::min<std::uint32_t>(kReply, text.tokens.size() - prompt);
  constexpr std::uint32_t context = 32768;
  const std::size_t vocab = model.config.vocab_size;
  const std::size_t hidden = model.config.hidden_size;
  rocm::Executor prefill(model, prompt, 1, context, &draft);
  rocm::Executor drafting(model, 16, 16, context, &draft);
  rocm::Executor plain(model, 16, 16, context);
  std::string error;
  const auto cache = prefill.CreateCache(context, &error);
  if (!cache)
    throw std::runtime_error(error);
  // Hashes of each position's residual after each layer and of its logits.
  using Trace = std::vector<std::vector<std::size_t>>;
  int fill = 0;
  const auto run = [&](rocm::Executor& decode, std::uint32_t width,
                       bool layers) {
    Trace trace(count);
    // Slots no token has written yet must not matter.
    if (hipMemset(cache->allocation, std::exchange(fill, 0x7A), cache->bytes) !=
        hipSuccess)
      throw std::runtime_error("filling the cache");
    prefill.Forward(*cache, std::span(text.tokens).first(prompt), 0, 1);
    prefill.Synchronize();
    std::uint32_t at = 0;
    const auto add = [&](const std::vector<float>& rows, std::size_t cols) {
      for (std::size_t r = 0; r * cols < rows.size(); ++r)
        trace[at + r].push_back(std::hash<std::string_view>{}(
            {reinterpret_cast<const char*>(&rows[r * cols]),
             cols * sizeof(float)}));
    };
    if (layers)
      decode.SetTap([&](std::uint32_t, const float* x, std::uint32_t rows,
                        hipStream_t stream) {
        std::vector<float> host(rows * hidden);
        if (hipStreamSynchronize(stream) != hipSuccess ||
            hipMemcpy(host.data(), x, host.size() * sizeof(float),
                      hipMemcpyDeviceToHost) != hipSuccess)
          throw std::runtime_error("reading residuals");
        add(host, hidden);
      });
    std::vector<float> logits;
    for (; at < count; at += width) {
      const std::uint32_t rows = std::min(width, count - at);
      decode.Forward(*cache, std::span(text.tokens).subspan(prompt + at, rows),
                     prompt + at, rows);
      decode.ReadLogits(&logits);
      add(logits, vocab);
    }
    decode.SetTap({});
    return trace;
  };
  for (const bool layers : {false, true}) {
    const Trace want = run(drafting, 1, layers);
    for (rocm::Executor* decode : {&plain, &drafting}) {
      for (const std::uint32_t width : {1U, 2U, 5U, 13U, 16U}) {
        const Trace got = run(*decode, width, layers);
        std::size_t differ = 0;
        std::size_t first = count;
        for (std::size_t t = 0; t < count; ++t) {
          if (got[t] == want[t])
            continue;
          first = std::min(first, t);
          ++differ;
        }
        std::printf("%s, %s, width %2u: %zu of %u positions differ",
                    layers ? "by layer" : "logits",
                    decode == &plain ? "plain" : "drafting", width, differ,
                    count);
        if (first < count) {
          const auto at = std::ranges::mismatch(got[first], want[first]).in1;
          std::printf("; first %u (row %zu), entry %td",
                      prompt + unsigned(first), first % width,
                      at - got[first].begin());
        }
        std::printf("\n");
      }
    }
  }
}

/// The chain of best scores through a block.
std::vector<std::int32_t> Chain(std::span<const std::int32_t> candidates,
                                const float* scores, std::size_t top_k) {
  std::vector<std::int32_t> out;
  std::size_t previous = 0;
  for (std::size_t t = 0; t < candidates.size() / top_k; ++t) {
    const float* row = scores + (t * top_k + previous) * top_k;
    previous =
        static_cast<std::size_t>(std::max_element(row, row + top_k) - row);
    out.push_back(candidates[t * top_k + previous]);
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string_view mode = argc > 3 ? argv[3] : "";
  if (mode != "bench" && (mode != "trace" || argc != 5) &&
      (mode != "exact" || argc < 5) && (mode != "reference" || argc < 6)) {
    std::fprintf(stderr,
                 "usage: %s MODEL_DIR DRAFT_DIR reference POSITIONS PROMPT...\n"
                 "       %s MODEL_DIR DRAFT_DIR bench\n"
                 "       %s MODEL_DIR DRAFT_DIR trace DEPTH\n"
                 "       %s MODEL_DIR DRAFT_DIR exact PROMPT...\n",
                 argv[0], argv[0], argv[0], argv[0]);
    return 2;
  }
  try {
    std::string error;
    const auto weights = ModelWeights::Open(argv[1], &error);
    const auto tokenizer = !weights ? nullptr
                           : weights->IsGguf()
                               ? Tokenizer::FromGguf(*weights->gguf(), &error)
                               : Tokenizer::FromDirectory(argv[1], &error);
    const auto draft =
        weights ? DraftWeights::Open(argv[2], weights->config, &error)
                : nullptr;
    const auto model =
        draft ? rocm::DeviceModel::Upload(*weights, &error) : nullptr;
    const auto device_draft =
        model ? rocm::DraftModel::Upload(*draft, &error) : nullptr;
    if (!device_draft)
      throw std::runtime_error(error);
    if (mode == "bench") {
      Bench(*model, *device_draft);
      return 0;
    }
    if (mode == "trace") {
      Trace(*model, *device_draft, std::strtoul(argv[4], nullptr, 10));
      return 0;
    }
    if (mode == "exact") {
      for (int p = 4; p < argc; ++p)
        Exact(*model, *device_draft, Reply(*model, *tokenizer, argv[p]));
      return 0;
    }
    const std::size_t count = std::strtoul(argv[4], nullptr, 10);
    const std::size_t block = draft->config.block_size;
    const std::size_t top_k = draft->config.top_k;
    rocm::Drafter drafter(*model, *device_draft, 1);
    for (int p = 5; p < argc; ++p) {
      Text text = Reply(*model, *tokenizer, argv[p]);
      AddFeatures(*model, draft->config, &text);
      const DraftReference plain(*weights, *draft, text.features, false);
      const DraftReference rounded(*weights, *draft, text.features, true);
      if (text.tokens.size() < text.prompt + block)
        throw std::runtime_error("the reply is too short");
      const auto size = static_cast<std::uint32_t>(text.tokens.size());
      rocm::Executor executor(*model, size, 1, size, device_draft.get());
      const auto cache = executor.CreateCache(size, &error);
      if (!cache)
        throw std::runtime_error(error);
      const std::size_t room = size - text.prompt - block;
      double lengths[3] = {};
      std::size_t same[2] = {};
      std::uint32_t done = 0;
      for (std::size_t n = 0; n < count; ++n) {
        const auto at =
            static_cast<std::uint32_t>(text.prompt + n * room / count);
        if (at > done)
          executor.Forward(
              *cache, std::span(text.tokens).subspan(done, at - done), done, 0);
        executor.Synchronize();
        done = at;
        const rocm::Drafter::Request request{cache.get(), at, text.tokens[at]};
        drafter.Draft(std::span(&request, 1));
        const auto a = plain.Draft(at, text.tokens[at]);
        const auto b = rounded.Draft(at, text.tokens[at]);
        const auto c = drafter.Lattice(0);
        const std::vector<std::int32_t> chains[3] = {
            Chain(a.candidates, a.scores.data(), top_k),
            Chain(b.candidates, b.scores.data(), top_k),
            Chain({c.candidates, (block - 1) * top_k}, c.scores, top_k)};
        for (int m = 0; m < 3; ++m) {
          std::size_t length = 0;
          while (length + 1 < block &&
                 chains[m][length] == text.tokens[at + 1 + length])
            ++length;
          lengths[m] += double(length);
        }
        for (std::size_t i = 0; i + 1 < block; ++i) {
          same[0] += chains[0][i] == chains[1][i];
          same[1] += chains[1][i] == chains[2][i];
        }
      }
      const std::size_t total = count * (block - 1);
      std::printf(
          "%zu + %zu tokens: matching prefix %.2f float, %.2f INT8, %.2f GPU; "
          "equal proposals of %zu: float and INT8 %zu, INT8 and GPU %zu\n",
          text.prompt, text.tokens.size() - text.prompt,
          lengths[0] / double(count), lengths[1] / double(count),
          lengths[2] / double(count), total, same[0], same[1]);
    }
  } catch (const std::exception& exception) {
    std::fprintf(stderr, "%s\n", exception.what());
    return 1;
  }
  return 0;
}
