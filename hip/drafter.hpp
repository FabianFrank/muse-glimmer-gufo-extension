#ifndef GUFO_MODELS_MUSE_GLIMMER_HIP_DRAFTER_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_HIP_DRAFTER_HPP_

#include <cstddef>
#include <cstdint>
#include <span>

#include "hip/device_model.hpp"
#include "hip/draft_layers.hpp"
#include "hip/draft_model.hpp"
#include "hip/executor.hpp"

namespace gufo::models::muse_glimmer::rocm {

/// The candidates of one block's positions after the anchor, as
/// DraftReference::Block.
struct DraftLattice {
  const std::int32_t* candidates;  ///< [kDraftBlock - 1][kCandidates]
  const float* scores;  ///< [kDraftBlock - 1][kCandidates][kCandidates]
};

/// Runs the drafter's blocks over the context Executor keeps. Calls must be
/// serialized with each other.
class Drafter {
public:
  /// Throws std::runtime_error when device memory runs out.
  Drafter(const DeviceModel& target, const DraftModel& draft,
          std::uint32_t max_blocks);
  ~Drafter();
  Drafter(const Drafter&) = delete;
  Drafter& operator=(const Drafter&) = delete;

  struct Request {
    KvCache* cache;
    std::uint32_t position;  ///< of the anchor; the context ends before it
    std::int32_t anchor;
  };
  /// Computes a block per request and waits for them. It overwrites the
  /// context slots of positions [position, position + kDraftBlock), which the
  /// target's next forwards write again.
  void Draft(std::span<const Request> requests);
  /// Valid until the next Draft.
  [[nodiscard]] DraftLattice Lattice(std::size_t request) const;

private:
  void ProjectBlocks(std::initializer_list<Projection> projections,
                     std::uint32_t rows);

  const DeviceModel& target_;
  const DraftModel& draft_;
  std::uint32_t max_blocks_;
  hipStream_t stream_{nullptr};
  void* scratch_{nullptr};
  void* host_{nullptr};
  // Host memory the device uses.
  std::int32_t *tokens_{nullptr}, *anchors_{nullptr}, *candidates_{nullptr};
  float* scores_{nullptr};
  float *x_{nullptr}, *h_{nullptr}, *y_{nullptr}, *dynamic_{nullptr};
  float *q_{nullptr}, *k_{nullptr}, *v_{nullptr};
  std::uint16_t* q_half_{nullptr};
  float *gate_{nullptr}, *up_{nullptr};
  float *condition_{nullptr}, *logits_{nullptr};
  DeviceActivations act_;
};

}  // namespace gufo::models::muse_glimmer::rocm

#endif  // GUFO_MODELS_MUSE_GLIMMER_HIP_DRAFTER_HPP_
