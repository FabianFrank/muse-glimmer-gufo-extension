#include "hip/device_model.hpp"

#include <cmath>
#include <cstdint>
#include <numbers>
#include <stdexcept>

#include "hip/layers.hpp"

namespace gufo::models::muse_glimmer::rocm {
namespace {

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
  [[nodiscard]] std::size_t size() const noexcept { return size_; }

private:
  std::uint8_t* base_;
  std::size_t size_{0};
};

void Place(const ModelWeights& weights, Arena& arena, DeviceModel* out) {
  const Config& c = weights.config;
  out->embedding = arena.Add(weights.embedding);
  out->lm_head = arena.Add(weights.lm_head);
  out->output_norm = arena.Add(weights.output_norm);
  out->layers.clear();
  for (std::uint32_t i = 0; i < c.num_layers; ++i) {
    const LayerWeights& w = weights.layers[i];
    DeviceLayer layer;
    layer.q = arena.Add(w.q);
    layer.k = arena.Add(w.k);
    layer.v = arena.Add(w.v);
    layer.attn_gate = arena.Add(w.attn_gate);
    layer.o = arena.Add(w.o);
    layer.ffn_gate = arena.Add(w.ffn_gate);
    layer.ffn_up = arena.Add(w.ffn_up);
    layer.ffn_down = arena.Add(w.ffn_down);
    layer.attn_norm = arena.Add(w.attn_norm);
    layer.post_attn_norm = arena.Add(w.post_attn_norm);
    layer.ffn_norm = arena.Add(w.ffn_norm);
    layer.post_ffn_norm = arena.Add(w.post_ffn_norm);
    if (c.IsSliding(i)) {
      std::vector<double> turns(kHeadDim / 2);
      for (std::size_t p = 0; p < turns.size(); ++p)
        turns[p] = std::pow(double{c.rope_theta[i]},
                            -2.0 * static_cast<double>(p) / kHeadDim) /
                   (2.0 * std::numbers::pi);
      layer.turns = static_cast<const double*>(
          arena.Add(turns.data(), turns.size() * sizeof(double)));
    }
    out->layers.push_back(layer);
  }
}

}  // namespace

DeviceModel::~DeviceModel() {
  if (allocation_ != nullptr)
    (void)hipFree(allocation_);
}

std::unique_ptr<DeviceModel> DeviceModel::Upload(const ModelWeights& weights,
                                                 std::string* error) {
  const Config& c = weights.config;
  const auto fail = [&](const std::string& what) {
    if (error != nullptr)
      *error = what;
    return nullptr;
  };
  if (c.head_dim != kHeadDim || c.num_heads != c.num_kv_heads * kShare ||
      c.hidden_size > kMaxNormColumns || c.hidden_size % 512 != 0 ||
      c.ffn_size % 512 != 0)
    return fail("muse_glimmer: the GPU kernels do not support this shape");
  std::unique_ptr<DeviceModel> model(new DeviceModel);
  model->config = c;
  try {
    Arena measure(nullptr);
    Place(weights, measure, model.get());
    model->bytes = measure.size();
    if (hipMalloc(&model->allocation_, model->bytes) != hipSuccess)
      return fail("muse_glimmer: no device memory for " +
                  std::to_string(model->bytes >> 20) + " MiB of weights");
    Arena arena(static_cast<std::uint8_t*>(model->allocation_));
    Place(weights, arena, model.get());
  } catch (const std::exception& exception) {
    return fail(std::string("muse_glimmer: ") + exception.what());
  }
  return model;
}

}  // namespace gufo::models::muse_glimmer::rocm
