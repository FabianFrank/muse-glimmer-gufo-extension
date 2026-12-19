#include "engine.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace gufo::models::muse_glimmer {
namespace {

/// A cancelled pass stops within a twelfth of its time or so.
constexpr std::size_t kCancelGroups = 13;

}  // namespace

Engine::Engine(std::unique_ptr<rocm::DeviceModel> model, EngineOptions options)
    : model_(std::move(model)),
      options_(options),
      prefill_(*model_, options.pass_rows, 1, options.max_context),
      decode_(*model_, rocm::kMaxGemvRows, kMaxBatch, options.max_context) {}

std::unique_ptr<Session> Engine::NewSession() const {
  auto session = std::make_unique<Session>();
  std::string error;
  session->cache = prefill_.CreateCache(options_.max_context, &error);
  if (!session->cache)
    throw std::runtime_error(error);
  return session;
}

void Engine::Announce(Session& session, std::uint32_t rows) {
  const std::uint32_t end = session.position + rows;
  if (session.hook != nullptr)
    session.hook->BeforeWrite(session.position, end);
  session.written = std::max(session.written, end);
}

bool Engine::Prefill(Session& session, std::span<const std::int32_t> tokens,
                     const PrefillControl& control) {
  const auto rows = static_cast<std::uint32_t>(tokens.size());
  if (tokens.empty() || tokens.size() > options_.pass_rows ||
      rows > options_.max_context - session.position)
    throw std::invalid_argument("muse_glimmer: prefill out of range");
  Announce(session, rows);
  const std::uint32_t start = session.position;
  const std::uint32_t layers = config().num_layers;
  const std::size_t groups =
      std::max(control.yield ? control.groups : 1,
               control.cancelled ? kCancelGroups : std::size_t{1});
  rocm::Executor::Between between;
  if (groups > 1) {
    between = [&](std::uint32_t layer) {
      const auto group = [&](std::size_t l) { return l * groups / layers; };
      if (group(layer + 1) == group(layer))
        return true;
      prefill_.Synchronize();
      if (control.cancelled && control.cancelled())
        return false;
      if (control.yield)
        control.yield();
      return true;
    };
  }
  const rocm::Executor::Run run{
      .cache = session.cache.get(), .rows = rows, .first_position = start};
  if (!prefill_.Forward(std::span(&run, 1), tokens, 1, between))
    return false;
  std::vector<float> last;
  prefill_.ReadLogits(&last);
  if (control.reached) {
    for (std::size_t i = 0; i < control.boundaries.size(); ++i) {
      const std::size_t boundary = control.boundaries[i];
      if (boundary <= start || boundary >= start + rows)
        throw std::invalid_argument("muse_glimmer: boundary outside the pass");
      session.position = static_cast<std::uint32_t>(boundary);
      prefill_.SelectLogits(session.position - start - 1);
      prefill_.ReadLogits(&session.logits);
      control.reached(i);
    }
  }
  session.position = start + rows;
  session.logits = std::move(last);
  return true;
}

void Engine::Decode(std::span<Session* const> sessions,
                    std::span<const std::int32_t> tokens) {
  if (sessions.empty() || sessions.size() > kMaxBatch ||
      sessions.size() != tokens.size())
    throw std::invalid_argument("muse_glimmer: decode out of range");
  std::vector<rocm::Executor::Run> runs;
  for (Session* session : sessions) {
    if (session->position >= options_.max_context)
      throw std::invalid_argument("muse_glimmer: the context is full");
    Announce(*session, 1);
    runs.push_back({.cache = session->cache.get(),
                    .rows = 1,
                    .first_position = session->position});
  }
  (void)decode_.Forward(runs, tokens,
                        static_cast<std::uint32_t>(tokens.size()));
  decode_.ReadLogits(&rows_);
  const std::size_t vocab = config().vocab_size;
  for (std::size_t i = 0; i < sessions.size(); ++i) {
    const auto row = std::span(rows_).subspan(i * vocab, vocab);
    sessions[i]->logits.assign(row.begin(), row.end());
    ++sessions[i]->position;
  }
}

}  // namespace gufo::models::muse_glimmer
