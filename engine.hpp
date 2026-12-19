#ifndef GUFO_MODELS_MUSE_GLIMMER_ENGINE_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_ENGINE_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "hip/device_model.hpp"
#include "hip/executor.hpp"
#include "weights.hpp"

namespace gufo::models::muse_glimmer {

/// Told before a session overwrites positions [first, end) of its cache, while
/// the old ones can still be read.
class WriteHook {
public:
  virtual ~WriteHook() = default;
  virtual void BeforeWrite(std::uint32_t first, std::uint32_t end) = 0;
};

/// One conversation. No device work is pending between engine calls.
struct Session {
  std::unique_ptr<rocm::KvCache> cache;
  std::uint32_t position{0};  ///< evaluated tokens
  /// End of the positions ever written, which an abandoned prefill leaves
  /// past `position`; a ring holds those before it.
  std::uint32_t written{0};
  std::vector<float> logits;  ///< after the last token; empty at the start
  WriteHook* hook{nullptr};
};

struct EngineOptions {
  std::uint32_t max_context{0};
  std::uint32_t pass_rows{2048};  ///< Most tokens of one prefill pass.
};

/// The language model and its sessions' forwards. Prefill and decode have
/// their own scratch, so other sessions may decode between the layers of a
/// prefill; calls must be serialized otherwise.
class Engine {
public:
  static constexpr std::uint32_t kMaxBatch = 8;

  /// Throws std::runtime_error when device memory runs out.
  Engine(std::unique_ptr<rocm::DeviceModel> model, EngineOptions options);

  [[nodiscard]] std::unique_ptr<Session> NewSession() const;

  struct PrefillControl {
    /// Layer groups to split the pass into; `yield` runs between them.
    std::size_t groups{1};
    std::function<void()> yield;
    std::function<bool()> cancelled;
    /// Token counts inside the pass, ascending, at which `reached` sees the
    /// session as if the pass ended there.
    std::span<const std::size_t> boundaries;
    std::function<void(std::size_t index)> reached;
  };
  /// Appends up to pass_rows tokens. False when cancelled, which leaves the
  /// session where it was.
  bool Prefill(Session& session, std::span<const std::int32_t> tokens,
               const PrefillControl& control);
  /// Appends one token to each of up to kMaxBatch sessions.
  void Decode(std::span<Session* const> sessions,
              std::span<const std::int32_t> tokens);

  [[nodiscard]] const Config& config() const { return model_->config; }
  [[nodiscard]] const EngineOptions& options() const { return options_; }
  [[nodiscard]] std::size_t WeightBytes() const { return model_->bytes; }
  [[nodiscard]] std::size_t SessionBytes() const {
    return prefill_.CacheBytes(options_.max_context);
  }
  [[nodiscard]] std::uint32_t RingRows() const {
    return prefill_.RingRows(options_.max_context);
  }

private:
  static void Announce(Session& session, std::uint32_t rows);

  std::unique_ptr<rocm::DeviceModel> model_;
  EngineOptions options_;
  rocm::Executor prefill_, decode_;
  std::vector<float> rows_;
};

}  // namespace gufo::models::muse_glimmer

#endif  // GUFO_MODELS_MUSE_GLIMMER_ENGINE_HPP_
