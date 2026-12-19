#ifndef GUFO_MODELS_MUSE_GLIMMER_HIP_ARENA_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_HIP_ARENA_HPP_

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

#include "hip/layers.hpp"
#include "weights.hpp"

namespace gufo::models::muse_glimmer::rocm {

/// Lays arrays out back to back; with a null base it only measures.
class Arena {
public:
  explicit Arena(std::uint8_t* base) : base_(base) {}

  const void* Add(const void* source, std::size_t bytes) {
    std::uint8_t* at = base_ == nullptr ? nullptr : base_ + size_;
    size_ += (bytes + 255) / 256 * 256;
    if (at != nullptr) {
      const hipError_t status =
          hipMemcpy(at, source, bytes, hipMemcpyHostToDevice);
      if (status != hipSuccess)
        throw std::runtime_error(std::string("weight upload: ") +
                                 hipGetErrorString(status));
    }
    return at;
  }
  DeviceMatrix Add(const PackedMatrix& m) {
    const std::size_t halves = std::size_t{m.rows} * (m.cols / kGroupSize);
    DeviceMatrix out{.rows = m.rows, .cols = m.cols};
    out.codes = static_cast<const std::uint32_t*>(
        Add(m.codes, std::size_t{m.rows} * m.cols / 2));
    out.scale = static_cast<const std::uint16_t*>(Add(m.scale, halves * 2));
    out.offset = static_cast<const std::uint16_t*>(Add(m.offset, halves * 2));
    return out;
  }
  const float* Add(const std::vector<float>& values) {
    return static_cast<const float*>(
        Add(values.data(), values.size() * sizeof(float)));
  }
  /// Rotary turns per position of each pair of a head.
  const double* AddTurns(double theta) {
    std::vector<double> turns(kHeadDim / 2);
    for (std::size_t p = 0; p < turns.size(); ++p)
      turns[p] = std::pow(theta, -2.0 * static_cast<double>(p) / kHeadDim) /
                 (2.0 * std::numbers::pi);
    return static_cast<const double*>(
        Add(turns.data(), turns.size() * sizeof(double)));
  }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }

private:
  std::uint8_t* base_;
  std::size_t size_{0};
};

}  // namespace gufo::models::muse_glimmer::rocm

#endif  // GUFO_MODELS_MUSE_GLIMMER_HIP_ARENA_HPP_
