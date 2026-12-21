#include "hip/device_model.hpp"

#include <cstdint>
#include <exception>

#include "hip/arena.hpp"
#include "hip/layers.hpp"

namespace gufo::models::muse_glimmer::rocm {
namespace {

void Place(const ModelWeights& weights, Arena& arena, DeviceModel* out) {
  const Config& c = weights.config;
  const bool gguf = weights.IsGguf();
  if (gguf) {
    out->gembedding = arena.AddTable(weights.ggml_embedding);
    out->glm_head = arena.Add(weights.ggml_lm_head);
  } else {
    out->embedding = arena.AddTable(weights.embedding);
    out->lm_head = arena.Add(weights.lm_head);
  }
  out->output_norm = arena.Add(weights.output_norm);
  out->layers.clear();
  for (std::uint32_t i = 0; i < c.num_layers; ++i) {
    const LayerWeights& w = weights.layers[i];
    DeviceLayer layer;
    if (gguf) {
      layer.gq = arena.Add(w.ggml.q);
      layer.gk = arena.Add(w.ggml.k);
      layer.gv = arena.Add(w.ggml.v);
      layer.gattn_gate = arena.Add(w.ggml.attn_gate);
      layer.go = arena.Add(w.ggml.o);
      layer.gffn_gate = arena.Add(w.ggml.ffn_gate);
      layer.gffn_up = arena.Add(w.ggml.ffn_up);
      layer.gffn_down = arena.Add(w.ggml.ffn_down);
      layer.q_norm = arena.Add(w.q_norm);
      layer.k_norm = arena.Add(w.k_norm);
    } else {
      layer.q = arena.Add(w.q);
      layer.k = arena.Add(w.k);
      layer.v = arena.Add(w.v);
      layer.attn_gate = arena.Add(w.attn_gate);
      layer.o = arena.Add(w.o);
      layer.ffn_gate = arena.Add(w.ffn_gate);
      layer.ffn_up = arena.Add(w.ffn_up);
      layer.ffn_down = arena.Add(w.ffn_down);
    }
    layer.attn_norm = arena.Add(w.attn_norm);
    layer.post_attn_norm = arena.Add(w.post_attn_norm);
    layer.ffn_norm = arena.Add(w.ffn_norm);
    layer.post_ffn_norm = arena.Add(w.post_ffn_norm);
    if (c.IsSliding(i))
      layer.turns = arena.AddTurns(c.rope_theta[i]);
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
