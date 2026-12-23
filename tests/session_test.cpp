// Sessions, their batches and their checkpoints, on a tiny random model.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <gufo/ext/transfer_pool.hpp>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "cache_adapter.hpp"
#include "check.hpp"
#include "engine.hpp"
#include "reference.hpp"
#include "tiny_model.hpp"

using namespace gufo::models::muse_glimmer;
namespace cache = gufo::cache;

namespace {

class Guard final : public cache::MutationGuard {
public:
  void BeforeOverwrite(cache::ComponentId, cache::Rows, cache::Rows) override {
    ++writes;
  }
  void BeforeRelease(cache::ComponentId, cache::Rows,
                     cache::Rows) noexcept override {}
  int writes{0};
};

struct Checkpoint {
  std::vector<cache::ComponentPosition> positions;
  std::vector<std::vector<std::byte>> bytes;
};

class Copies {
public:
  explicit Copies(cache::Adapter& adapter) : adapter_(adapter), pool_(4) {}

  /// Copies in pieces of `step` rows, through pinned memory or not.
  Checkpoint Capture(cache::Slot& slot, std::size_t step, bool pinned) {
    Checkpoint out{.positions = adapter_.Positions(slot), .bytes = {}};
    for (const auto& d : adapter_.Components()) {
      auto& bytes = out.bytes.emplace_back();
      if (!cache::HasRows(d.kind)) {
        bytes.resize(d.state_bytes);
        const auto lease = pool_.TryAcquire();
        Wait(adapter_.CapturePrivate(slot, d.id, bytes, *lease));
        continue;
      }
      const auto rows = out.positions.front().valid_rows;
      const auto first = cache::FirstChunkRow(d, rows);
      bytes.resize((rows - first) * d.row_bytes);
      for (auto at = first; at < rows; at += step) {
        const auto end = std::min<cache::Rows>(at + step, rows);
        const std::span piece(bytes.data() + (at - first) * d.row_bytes,
                              (end - at) * d.row_bytes);
        const auto lease = pool_.TryAcquire();
        if (pinned) {
          const Pinned memory(piece.size());
          Wait(adapter_.CopyRowsOut(slot, d.id, at, end,
                                    {memory.data, piece.size()}, *lease));
          std::memcpy(piece.data(), memory.data, piece.size());
        } else {
          Wait(adapter_.CopyRowsOut(slot, d.id, at, end, piece, *lease));
        }
      }
    }
    return out;
  }

  void Restore(cache::Slot& slot, const Checkpoint& from, std::size_t step) {
    adapter_.BeginRestore(slot, from.positions);
    CHECK(!slot.IsValid());
    std::size_t i = 0;
    for (const auto& d : adapter_.Components()) {
      const auto& bytes = from.bytes[i++];
      if (!cache::HasRows(d.kind)) {
        const auto lease = pool_.TryAcquire();
        Wait(adapter_.LoadPrivate(slot, d.id, bytes, *lease));
        continue;
      }
      const auto rows = from.positions.front().valid_rows;
      const auto first = cache::FirstChunkRow(d, rows);
      for (auto at = first; at < rows; at += step) {
        const auto end = std::min<cache::Rows>(at + step, rows);
        const auto size = (end - at) * d.row_bytes;
        const Pinned memory(size);
        std::memcpy(memory.data, bytes.data() + (at - first) * d.row_bytes,
                    size);
        const auto lease = pool_.TryAcquire();
        Wait(adapter_.CopyRowsIn(slot, d.id, at, end, {memory.data, size},
                                 *lease));
      }
    }
    CHECK(adapter_.Validate(slot, from.positions));
    CHECK(slot.IsValid());
  }

private:
  struct Pinned {
    explicit Pinned(std::size_t size) {
      void* memory = nullptr;
      CHECK(hipHostMalloc(&memory, size) == hipSuccess);
      data = static_cast<std::byte*>(memory);
    }
    ~Pinned() { (void)hipHostFree(data); }
    Pinned(const Pinned&) = delete;
    Pinned& operator=(const Pinned&) = delete;
    std::byte* data;
  };
  static void Wait(cache::Completion done) {
    CHECK(done.Wait() == cache::TransferResult::kSucceeded);
  }
  cache::Adapter& adapter_;
  gufo::hip::TransferPool pool_;
};

void Run(const test::TinyModel& files, const test::TinyDraft* draft_files) {
  std::string error;
  const auto weights = ModelWeights::Open(files.path, &error);
  CHECK(weights);
  constexpr std::uint32_t kPass = 40;
  std::unique_ptr<rocm::DraftModel> draft;
  if (draft_files != nullptr) {
    const auto draft_weights =
        DraftWeights::Open(draft_files->path, weights->config, &error);
    CHECK(draft_weights);
    draft = rocm::DraftModel::Upload(*draft_weights, &error);
    CHECK(draft);
  }
  const auto engine = std::make_shared<Engine>(
      rocm::DeviceModel::Upload(*weights, &error), std::move(draft),
      EngineOptions{.max_context = 640, .pass_rows = kPass});
  CacheAdapter adapter(engine, {1}, false);
  Guard guard;
  Copies copies(adapter);

  std::vector<std::int32_t> tokens(600);
  for (std::size_t i = 0; i < tokens.size(); ++i)
    tokens[i] = static_cast<std::int32_t>((i * i + i / 3) % 16);
  const auto session = [](cache::Slot& slot) -> Session& {
    return dynamic_cast<CacheSlot&>(slot).session();
  };
  const auto prefill = [&](cache::Slot& slot, std::size_t end) {
    Session& s = session(slot);
    while (s.position < end) {
      const auto rows = std::min<std::size_t>(end - s.position, kPass);
      CHECK(
          engine->Prefill(s, std::span(tokens).subspan(s.position, rows), {}));
    }
  };
  /// Logits after each of `count` further tokens.
  const auto decode = [&](cache::Slot& slot, std::size_t count) {
    std::vector<float> out;
    Session* s = &session(slot);
    for (std::size_t i = 0; i < count; ++i) {
      engine->Decode(std::span(&s, 1),
                     std::span(tokens).subspan(s->position, 1));
      out.insert(out.end(), s->logits.begin(), s->logits.end());
    }
    return out;
  };

  // A restored checkpoint continues exactly as its source does, from inside a
  // key tile and after the ring wrapped, into a slot with other contents.
  const auto source = adapter.CreateSlot(guard);
  const auto target = adapter.CreateSlot(guard);
  CHECK(engine->RingRows() < 200);
  prefill(*target, 333);
  for (const std::size_t end : {5U, 100U, 407U, 512U}) {
    prefill(*source, end);
    const auto logits = session(*source).logits;
    const auto checkpoint = copies.Capture(*source, 7, true);
    const auto again = copies.Capture(*source, 1000, false);
    CHECK(checkpoint.bytes == again.bytes);
    copies.Restore(*target, checkpoint, 11);
    CHECK(session(*target).position == end);
    CHECK(session(*target).logits == logits);
    CHECK(decode(*target, 20) == decode(*source, 20));
  }

  // Rows given for tokens act as the embeddings they replace, wherever a pass
  // splits them.
  {
    CHECK(adapter.Invalidate(*target));
    prefill(*target, 100);
    const std::size_t first = 13, count = 86;
    const std::size_t hidden = weights->config.hidden_size;
    std::vector<float> rows(count * hidden);
    auto replaced = tokens;
    for (std::size_t i = 0; i < count; ++i) {
      const std::span row(rows.data() + i * hidden, hidden);
      DecodeRow(weights->embedding, std::uint32_t(tokens[first + i]),
                row.data());
      double sum = 0.0;
      for (const float value : row)
        sum += double{value} * value;
      for (float& value : row)
        value /= float(std::sqrt(sum / double(hidden) + 1e-5));
      replaced[first + i] = 0;
    }
    float* device = nullptr;
    CHECK(hipMalloc(reinterpret_cast<void**>(&device), rows.size() * 4) ==
          hipSuccess);
    CHECK(hipMemcpy(device, rows.data(), rows.size() * 4,
                    hipMemcpyHostToDevice) == hipSuccess);
    const auto other = adapter.CreateSlot(guard);
    const auto distance = [&](bool with_rows) {
      CHECK(adapter.Invalidate(*other));
      Session& s = session(*other);
      while (s.position < 100) {
        const std::size_t at = s.position;
        const std::size_t end = std::min<std::size_t>(at + kPass, 100);
        const std::size_t from = std::max(at, first);
        const std::size_t to = std::min(end, first + count);
        const rocm::Executor::InputRows input{
            .data = device + (from - first) * hidden,
            .row = std::uint32_t(from - at),
            .count = std::uint32_t(to - std::min(from, to))};
        Engine::PrefillControl control;
        if (with_rows && input.count > 0)
          control.inputs = std::span(&input, 1);
        CHECK(engine->Prefill(s, std::span(replaced).subspan(at, end - at),
                              control));
      }
      float worst = 0.0F;
      for (std::size_t i = 0; i < s.logits.size(); ++i)
        worst = std::max(worst,
                         std::fabs(s.logits[i] - session(*target).logits[i]));
      return worst;
    };
    const float with_rows = distance(true);
    const float without = distance(false);
    std::printf("input rows: %.2e, without them %.2e\n", with_rows, without);
    CHECK(with_rows < 0.01F * without);
    (void)hipFree(device);
  }

  // An incomplete restore is refused, and the slot recovers by a reset.
  {
    const auto checkpoint = copies.Capture(*source, 64, true);
    adapter.BeginRestore(*target, checkpoint.positions);
    CHECK(!adapter.Validate(*target, checkpoint.positions));
    CHECK(!target->IsValid());
    CHECK(adapter.Invalidate(*target) && target->IsValid());
    CHECK(session(*target).position == 0);
  }

  // A checkpoint inside a pass equals the state of a pass that ends there,
  // though later rows of the pass were written.
  CHECK(adapter.Invalidate(*source));
  prefill(*source, 400);
  std::vector<Checkpoint> inside;
  {
    const std::vector<std::size_t> boundaries{403, 429};
    Engine::PrefillControl control;
    control.boundaries = boundaries;
    control.reached = [&](std::size_t) {
      inside.push_back(copies.Capture(*source, 64, true));
    };
    CHECK(engine->Prefill(session(*source),
                          std::span(tokens).subspan(400, kPass), control));
    CHECK(session(*source).position == 440 && inside.size() == 2);
  }
  copies.Restore(*target, inside[1], 64);
  prefill(*target, 440);
  const auto after = decode(*target, 8);
  const auto straight = decode(*source, 8);
  CHECK(after.size() == straight.size());
  for (std::size_t i = 0; i < after.size(); ++i)
    CHECK(std::fabs(after[i] - straight[i]) < 0.01F);

  // A cancelled pass leaves the session where it was, and other sessions may
  // decode between a pass's layers.
  CHECK(adapter.Invalidate(*source));
  CHECK(adapter.Invalidate(*target));
  prefill(*source, 120);
  prefill(*target, 120);
  const auto expected = decode(*target, 12);
  CHECK(adapter.Invalidate(*target));
  prefill(*target, 120);
  {
    const auto before = session(*source).logits;
    Engine::PrefillControl control;
    control.cancelled = [] { return true; };
    CHECK(!engine->Prefill(session(*source),
                           std::span(tokens).subspan(120, kPass), control));
    CHECK(session(*source).position == 120);
    CHECK(session(*source).logits == before);
    std::vector<float> got;
    control.cancelled = {};
    control.groups = 4;
    control.yield = [&] {
      const auto row = decode(*target, 4);
      got.insert(got.end(), row.begin(), row.end());
    };
    CHECK(engine->Prefill(session(*source),
                          std::span(tokens).subspan(120, kPass), control));
    CHECK(got == expected);
    const auto yielded = session(*source).logits;
    CHECK(adapter.Invalidate(*source));
    prefill(*source, 160);
    CHECK(session(*source).logits == yielded);
  }

  // A batch of sessions at different positions computes what each would.
  const auto third = adapter.CreateSlot(guard);
  prefill(*third, 37);
  std::vector<std::vector<float>> alone;
  std::vector<Session*> batch;
  std::vector<std::int32_t> next;
  for (cache::Slot* slot : {source.get(), target.get(), third.get()}) {
    const auto checkpoint = copies.Capture(*slot, 64, true);
    alone.push_back(decode(*slot, 1));
    copies.Restore(*slot, checkpoint, 64);
    batch.push_back(&session(*slot));
    next.push_back(tokens[batch.back()->position]);
  }
  engine->Decode(batch, next);
  for (std::size_t i = 0; i < batch.size(); ++i)
    CHECK(batch[i]->logits == alone[i]);
  CHECK(guard.writes > 0);

  // So does a Verify of more rows than one session may have.
  constexpr std::size_t kEach = 10;
  static_assert(3 * kEach > Engine::kMaxSessionRows);
  std::vector<std::vector<float>> turns;
  std::vector<Engine::Sequence> together;
  for (cache::Slot* slot : {source.get(), target.get(), third.get()}) {
    const auto checkpoint = copies.Capture(*slot, 64, true);
    turns.push_back(decode(*slot, kEach));
    copies.Restore(*slot, checkpoint, 64);
    Session& s = session(*slot);
    together.push_back({&s, std::span(tokens).subspan(s.position, kEach)});
  }
  engine->Verify(together);
  for (std::size_t i = 0; i < turns.size(); ++i) {
    const std::size_t vocab = turns[i].size() / kEach;
    for (std::size_t t = 0; t < kEach; ++t)
      CHECK(std::ranges::equal(engine->VerifiedLogits(i * kEach + t),
                               std::span(turns[i]).subspan(t * vocab, vocab)));
  }

  // Verifying several tokens equals decoding them, and drafting and rejected
  // tokens leave no trace.
  const auto lattice = [&](cache::Slot& slot) {
    Session& s = session(slot);
    const Engine::DraftRequest request{&s, tokens[s.position]};
    engine->Draft(std::span(&request, 1));
    const auto out = engine->Lattice(0);
    constexpr std::size_t k = rocm::kCandidates;
    return std::vector<float>(out.scores,
                              out.scores + Engine::kMaxDrafts * k * k);
  };
  CHECK(adapter.Invalidate(*source));
  prefill(*source, 211);
  const auto start = copies.Capture(*source, 64, true);
  const auto one_by_one = decode(*source, 24);
  const auto drafted =
      engine->has_drafter() ? lattice(*source) : std::vector<float>{};
  copies.Restore(*target, start, 64);
  std::vector<float> verified;
  while (verified.size() < one_by_one.size()) {
    Session& s = session(*target);
    if (engine->has_drafter())
      (void)lattice(*target);
    std::vector<std::int32_t> some(tokens.begin() + s.position,
                                   tokens.begin() + s.position + 5);
    for (std::size_t i = 3; i < 5; ++i)
      some[i] = (some[i] + 1) % 16;  // not what comes next
    const Engine::Sequence sequence{&s, some};
    engine->Verify(std::span(&sequence, 1));
    for (std::size_t i = 0; i < 3; ++i) {
      engine->Accept(s, i);
      verified.insert(verified.end(), s.logits.begin(), s.logits.end());
    }
  }
  CHECK(verified == one_by_one);
  if (engine->has_drafter()) {
    CHECK(lattice(*target) == drafted);
    // Up to the last position, where a block passes the context's end.
    CHECK(adapter.Invalidate(*target));
    tokens.resize(640, 3);
    prefill(*target, 639);
    const auto last = lattice(*target);
    CHECK(std::ranges::all_of(last, [](float x) { return std::isfinite(x); }));
    const auto end = copies.Capture(*target, 64, true);
    CHECK(adapter.Invalidate(*source));
    copies.Restore(*source, end, 64);
    CHECK(lattice(*source) == last);
  }
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
    return 77;
  const test::TinyModel files;
  const test::TinyDraft draft_files;
  Run(files, nullptr);
  Run(files, &draft_files);
  return 0;
}
