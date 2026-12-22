#include "draft_policy.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

namespace gufo::models::muse_glimmer {
namespace {

double At(std::span<const double> times, std::size_t i) {
  return times[std::min(i, times.size() - 1)];
}

}  // namespace

// Measured on a Radeon 8060S at short depth (draft_probe bench, E25).
const DraftCosts kInt4Costs{
    .forward_ms = {0.0,  67.0, 67.0, 67.2, 67.4, 67.8, 67.9, 68.0, 68.2,
                   69.0, 69.1, 69.0, 69.2, 69.8, 70.1, 69.9, 70.1, 84.3,
                   84.3, 84.4, 83.7, 83.9, 84.0, 84.2, 84.4, 85.0, 85.1,
                   85.2, 85.3, 85.6, 85.9, 85.9, 86.1},
    .draft_ms = {0.0, 11.1, 13.0, 16.9, 18.1, 21.8, 22.9, 27.4, 28.5}};
const DraftCosts kGgufCosts{
    .forward_ms = {0.0,   75.8,  75.6,  75.9,  76.3,  77.0,  77.4,
                   77.8,  78.1,  79.1,  79.6,  79.9,  80.1,  80.7,
                   81.0,  81.3,  81.4,  99.6,  99.5,  100.5, 100.7,
                   102.2, 102.4, 103.1, 103.3, 110.5, 110.9, 110.4,
                   110.8, 114.2, 114.7, 115.2, 115.5},
    .draft_ms = {0.0, 12.3, 18.9, 31.7, 36.7, 44.0, 48.9, 56.5, 59.5}};

DraftChain WalkLattice(std::span<const std::int32_t> candidates,
                       std::span<const float> scores, std::size_t drafts,
                       std::size_t top_k,
                       const sampling::SamplerState& sampler) {
  const auto& config = sampler.config();
  const bool sampled = config.temperature > 0.0F;
  const double temperature = sampled ? double{config.temperature} : 1.0;
  sampling::SamplerState ahead = sampler;  // only its uniforms are used
  DraftChain out;
  std::vector<double> p(top_k);
  std::vector<std::size_t> order(top_k);
  std::size_t previous = 0;
  for (std::size_t t = 0; t < drafts; ++t) {
    const auto row = scores.subspan((t * top_k + previous) * top_k, top_k);
    const double top = *std::ranges::max_element(row);
    double total = 0.0;
    for (std::size_t i = 0; i < top_k; ++i)
      total += p[i] = std::exp((row[i] - top) / temperature);
    // A NaN or infinite score has no distribution: end the chain here.
    if (!std::isfinite(top) || !std::isfinite(total))
      break;
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::ranges::stable_sort(
        order, [&](std::size_t a, std::size_t b) { return p[a] > p[b]; });
    std::size_t pick = order.front();
    double kept = total;
    if (sampled) {
      // The sampler draws through its candidates from the best down.
      std::size_t count = 0;
      kept = 0.0;
      while (count < top_k && (count == 0 || (kept < config.top_p * total &&
                                              p[order[count]] >= config.min_p)))
        kept += p[order[count++]];
      double draw = ahead.Uniform() * kept;
      std::size_t i = 0;
      while (i + 1 < count && draw >= p[order[i]])
        draw -= p[order[i++]];
      pick = order[i];
    }
    out.tokens.push_back(candidates[t * top_k + pick]);
    out.confidence.push_back(static_cast<float>(p[pick] / kept));
    previous = pick;
  }
  return out;
}

DraftCalibration::DraftCalibration(bool sampled) {
  constexpr double kWeight = 16.0;
  for (std::size_t b = 0; b < kBins; ++b) {
    // The middle of the bin; a sampled draft shares its uniform with the
    // target, so an unlikely one is accepted more often than its probability.
    constexpr std::array<double, kBins> kMiddle{
        0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.93, 0.97, 0.99};
    seen_[b] = kWeight;
    accepted_[b] = kWeight * (sampled ? 0.3 + 0.69 * kMiddle[b] : kMiddle[b]);
  }
}

std::size_t DraftCalibration::Bin(float confidence) {
  if (confidence < 0.9F)
    return static_cast<std::size_t>(std::max(confidence, 0.0F) * 10.0F);
  return confidence < 0.95F ? 9 : confidence < 0.98F ? 10 : 11;
}

double DraftCalibration::Estimate(float confidence) const {
  if (!std::isfinite(confidence))
    return 0.0;
  const std::size_t b = Bin(confidence);
  return accepted_[b] / seen_[b];
}

void DraftCalibration::Observe(float confidence, bool accepted) {
  constexpr double kWindow = 1024.0;
  if (!std::isfinite(confidence))
    return;
  const std::size_t b = Bin(confidence);
  seen_[b] += 1.0;
  accepted_[b] += accepted ? 1.0 : 0.0;
  if (seen_[b] > kWindow) {  // forget slowly
    seen_[b] /= 2.0;
    accepted_[b] /= 2.0;
  }
}

std::vector<std::size_t> ChooseWidths(std::span<const DraftChain> chains,
                                      const DraftCalibration& calibration,
                                      std::size_t max_rows,
                                      const DraftCosts& costs) {
  std::vector<std::size_t> widths(chains.size());
  std::vector<std::size_t> best = widths;
  std::vector<double> reach(chains.size());
  const auto next = [&](std::size_t i) {
    const auto& confidence = chains[i].confidence;
    return widths[i] < confidence.size()
               ? reach[i] * calibration.Estimate(confidence[widths[i]])
               : -1.0;
  };
  std::ranges::fill(reach, 1.0);
  const double spent = At(costs.draft_ms, chains.size());
  std::size_t rows = chains.size();
  auto expected = static_cast<double>(rows);
  double best_rate = expected / (spent + At(costs.forward_ms, rows));
  while (rows < max_rows) {
    std::size_t pick = 0;
    for (std::size_t i = 1; i < chains.size(); ++i) {
      if (next(i) > next(pick))
        pick = i;
    }
    const double gain = next(pick);
    if (gain < 0.0)
      break;
    reach[pick] = gain;
    ++widths[pick];
    ++rows;
    expected += gain;
    const double rate = expected / (spent + At(costs.forward_ms, rows));
    if (rate > best_rate) {
      best_rate = rate;
      best = widths;
    }
  }
  return best;
}

bool DraftBackoff::Draft() {
  if (skip_ == 0)
    return true;
  --skip_;
  return false;
}

void DraftBackoff::Observe(std::size_t tokens, std::size_t sessions,
                           std::size_t rows, const DraftCosts& costs) {
  // The tokens plain steps would have given in the same time.
  tokens_ += static_cast<double>(tokens);
  plain_ += (At(costs.draft_ms, sessions) + At(costs.forward_ms, rows)) /
            At(costs.forward_ms, sessions);
  if (++cycles_ < 8)
    return;
  penalty_ = tokens_ < plain_ ? std::clamp(2 * penalty_, 8, 64) : 0;
  skip_ = penalty_;
  tokens_ = plain_ = 0.0;
  cycles_ = 0;
}

}  // namespace gufo::models::muse_glimmer
