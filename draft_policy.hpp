#ifndef GUFO_MODELS_MUSE_GLIMMER_DRAFT_POLICY_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_DRAFT_POLICY_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/sampling.hpp>
#include <span>
#include <vector>

namespace gufo::models::muse_glimmer {

/// Drafted tokens and the probability the drafter gave each.
struct DraftChain {
  std::vector<std::int32_t> tokens;
  std::vector<float> confidence;
};

/// Walks a lattice (DraftReference::Block) of `drafts` positions with `top_k`
/// candidates. Greedy requests take the best candidate after each other.
/// Sampled ones draw from the drafter's distribution under the request's
/// temperature, top-p and min-p, with the uniforms the sampler will use for the
/// same positions: both then tend to pick the same token. The chain ends before
/// a position whose scores are not all finite.
[[nodiscard]] DraftChain WalkLattice(std::span<const std::int32_t> candidates,
                                     std::span<const float> scores,
                                     std::size_t drafts, std::size_t top_k,
                                     const sampling::SamplerState& sampler);

/// How often drafts of a given confidence are accepted, learned from outcomes
/// on top of a prior. A confidence that is not finite is never observed and
/// estimates 0.
class DraftCalibration {
public:
  explicit DraftCalibration(bool sampled);
  [[nodiscard]] double Estimate(float confidence) const;
  void Observe(float confidence, bool accepted);

private:
  static constexpr std::size_t kBins = 12;
  [[nodiscard]] static std::size_t Bin(float confidence);
  std::array<double, kBins> seen_{}, accepted_{};
};

/// Milliseconds of a forward by its rows and of a draft by its sessions.
struct DraftCosts {
  std::array<double, 33> forward_ms;
  std::array<double, 9> draft_ms;
};
extern const DraftCosts kInt4Costs;  ///< Meta's INT4 safetensors
extern const DraftCosts kGgufCosts;  ///< Unsloth's UD-IQ4_XS

/// How many drafts of each session to verify in one forward of at most
/// `max_rows` rows, the sessions' own tokens included: rows go to the drafts
/// most likely to be reached and accepted while those add more tokens per
/// millisecond than the forward yields without them. The times are fixed, so
/// the choice depends only on what was drafted before. The chains' drafting
/// time is spent already.
[[nodiscard]] std::vector<std::size_t> ChooseWidths(
    std::span<const DraftChain> chains, const DraftCalibration& calibration,
    std::size_t max_rows, const DraftCosts& costs = kInt4Costs);

/// Stops drafting for a request whose drafts do not pay for themselves, and
/// tries again later.
class DraftBackoff {
public:
  /// Whether to draft in this step.
  [[nodiscard]] bool Draft();
  /// A step that drafted for `sessions` sessions and verified `rows` rows in
  /// all emitted `tokens` for this one.
  void Observe(std::size_t tokens, std::size_t sessions, std::size_t rows,
               const DraftCosts& costs = kInt4Costs);

private:
  double tokens_{0.0}, plain_{0.0};
  int cycles_{0}, skip_{0}, penalty_{0};
};

}  // namespace gufo::models::muse_glimmer

#endif  // GUFO_MODELS_MUSE_GLIMMER_DRAFT_POLICY_HPP_
