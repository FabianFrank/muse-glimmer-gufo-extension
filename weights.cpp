#include "weights.hpp"

#include <exception>
#include <string>
#include <utility>

#include "tensor_files.hpp"

namespace gufo::models::muse_glimmer {

std::unique_ptr<ModelWeights> ModelWeights::Open(
    const std::filesystem::path& directory, std::string* error) {
  auto config = Config::FromDirectory(directory, error);
  if (!config)
    return nullptr;
  try {
    std::unique_ptr<ModelWeights> model(new ModelWeights());
    const TensorFiles tensors(directory, &model->shards_);
    const Config& c = *config;
    const std::string root = "model.language_model.";
    model->embedding =
        tensors.Packed(root + "embed_tokens", c.vocab_size, c.hidden_size);
    model->lm_head = tensors.Packed("lm_head", c.vocab_size, c.hidden_size);
    model->output_norm = tensors.Norm(root + "norm", c.hidden_size, 0.0F);
    model->layers.reserve(c.num_layers);
    for (std::uint32_t i = 0; i < c.num_layers; ++i) {
      const std::string layer = root + "layers." + std::to_string(i) + ".";
      const std::string attn = layer + "self_attn.";
      const std::string mlp = layer + "mlp.";
      model->layers.push_back({
          .q = tensors.Packed(attn + "q_proj", c.QDim(), c.hidden_size),
          .k = tensors.Packed(attn + "k_proj", c.KvDim(), c.hidden_size),
          .v = tensors.Packed(attn + "v_proj", c.KvDim(), c.hidden_size),
          .attn_gate =
              tensors.Packed(attn + "gate_proj", c.QDim(), c.hidden_size),
          .o = tensors.Packed(attn + "o_proj", c.hidden_size, c.QDim()),
          .ffn_gate =
              tensors.Packed(mlp + "gate_proj", c.ffn_size, c.hidden_size),
          .ffn_up = tensors.Packed(mlp + "up_proj", c.ffn_size, c.hidden_size),
          .ffn_down =
              tensors.Packed(mlp + "down_proj", c.hidden_size, c.ffn_size),
          .attn_norm =
              tensors.Norm(layer + "input_layernorm", c.hidden_size, 1.0F),
          .post_attn_norm = tensors.Norm(layer + "post_attention_layernorm",
                                         c.hidden_size, 1.0F),
          .ffn_norm = tensors.Norm(layer + "pre_feedforward_layernorm",
                                   c.hidden_size, 1.0F),
          .post_ffn_norm = tensors.Norm(layer + "post_feedforward_layernorm",
                                        c.hidden_size, 1.0F),
      });
    }
    model->config = std::move(*config);
    return model;
  } catch (const std::exception& failure) {
    if (error != nullptr)
      *error = failure.what();
    return nullptr;
  }
}

}  // namespace gufo::models::muse_glimmer
