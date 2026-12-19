#include "draft_weights.hpp"

#include <cstddef>
#include <exception>
#include <fstream>
#include <iterator>
#include <utility>

#include "json_fields.hpp"
#include "tensor_files.hpp"

namespace gufo::models::muse_glimmer {
namespace {

using safetensors::Dtype;

DraftConfig ParseOrThrow(std::string_view text, const Config& target) {
  const json::Value root = json::parse(text);
  const json::Value& names = Member(root, "architectures");
  Require(names.is_array() && names.items().size() == 1 &&
              names.items()[0].str() == "DFlash2DraftModel",
          "not a DFlash2 drafter");
  const json::Value& quant = Member(root, "quantization_config");
  Require(quant.member_str("quant_method") == "fractional_q4" &&
              quant.member_str("format") == "packed" &&
              quant.member_size("bits") == 4 &&
              quant.member_size("group_size") == kGroupSize,
          "weights are not packed INT4 with groups of 256 (use the "
          "Muse-Glimmer-1.5-30B-INT4-assistant repository)");
  DraftConfig c;
  c.num_layers = Positive(root, "num_hidden_layers");
  c.hidden_size = Positive(root, "hidden_size");
  c.ffn_size = Positive(root, "intermediate_size");
  c.num_heads = Positive(root, "num_attention_heads");
  c.num_kv_heads = Positive(root, "num_key_value_heads");
  c.head_dim = Positive(root, "head_dim");
  c.vocab_size = Positive(root, "vocab_size");
  c.sliding_window = Positive(root, "sliding_window");
  c.rms_eps = PositiveReal(root, "rms_norm_eps");
  const json::Value& rope = Member(root, "rope_parameters");
  c.rope_theta = PositiveReal(rope, "rope_theta");
  Require(rope.member_str("rope_type") == "default", "unknown rope_type");
  Require(root.member_str("hidden_act") == "silu", "hidden_act is not silu");
  Require(!Member(root, "attention_bias").as_bool(true),
          "attention biases are not supported");
  const auto& types = Member(root, "layer_types").items();
  Require(types.size() == c.num_layers,
          "layer_types does not cover every layer");
  for (const json::Value& type : types)
    Require(type.str() == "sliding_attention",
            "only sliding attention is supported");

  const json::Value& d = Member(root, "dflash_config");
  c.block_size = Positive(d, "block_size");
  c.mask_token = static_cast<std::int32_t>(Positive(d, "mask_token_id"));
  c.conv_group = Positive(d, "conv_group_size");
  c.rank = Positive(d, "selector_rank");
  c.top_k = Positive(d, "selector_top_k");
  Require(Positive(d, "conv_kernel_size") == kConvTaps,
          "conv_kernel_size is not 2");
  for (const json::Value& layer : Member(d, "target_layer_ids").items()) {
    const std::size_t id = layer.as_size(target.num_layers);
    Require(id < target.num_layers &&
                (c.target_layers.empty() || id > c.target_layers.back()),
            "target_layer_ids are not ascending layers of the model");
    c.target_layers.push_back(static_cast<std::uint32_t>(id));
  }
  Require(!c.target_layers.empty(), "target_layer_ids is empty");
  Require(Positive(root, "num_target_layers") == target.num_layers &&
              c.hidden_size == target.hidden_size &&
              c.vocab_size == target.vocab_size,
          "it drafts for another model");
  Require(c.block_size > 1 && c.top_k <= c.vocab_size &&
              static_cast<std::uint32_t>(c.mask_token) < c.vocab_size,
          "invalid dflash_config");
  Require(c.num_heads % c.num_kv_heads == 0 && c.head_dim % 2 == 0 &&
              c.hidden_size % c.conv_group == 0 &&
              c.ffn_size % kGroupSize == 0 && c.QDim() % kGroupSize == 0,
          "unsupported dimensions");
  return c;
}

}  // namespace

std::optional<DraftConfig> DraftConfig::Parse(std::string_view json,
                                              const Config& target,
                                              std::string* error) {
  try {
    return ParseOrThrow(json, target);
  } catch (const std::exception& failure) {
    if (error != nullptr)
      *error = std::string("drafter config.json: ") + failure.what();
    return std::nullopt;
  }
}

std::unique_ptr<DraftWeights> DraftWeights::Open(
    const std::filesystem::path& directory, const Config& target,
    std::string* error) {
  try {
    std::ifstream file(directory / "config.json", std::ios::binary);
    if (!file)
      throw std::runtime_error("cannot read " +
                               (directory / "config.json").string());
    const std::string text{std::istreambuf_iterator<char>(file), {}};
    auto config = DraftConfig::Parse(text, target, error);
    if (!config)
      return nullptr;
    std::unique_ptr<DraftWeights> out(new DraftWeights());
    const TensorFiles tensors(directory, &out->shards_);
    const DraftConfig& c = *config;
    const std::uint64_t hidden = c.hidden_size;
    const auto fused =
        c.hidden_size * static_cast<std::uint32_t>(c.target_layers.size());
    out->fuse = tensors.Packed("fc", c.hidden_size, fused);
    out->context_norm = tensors.Norm("hidden_norm", c.hidden_size, 0.0F);
    out->output_norm = tensors.Norm("norm", c.hidden_size, 0.0F);
    const std::string selector = "candidate_selector.";
    out->selector = tensors.Get(selector + "hidden_projection.weight",
                                Dtype::kBF16, {c.rank, hidden});
    out->predecessor = tensors.Get(selector + "predecessor_codebook",
                                   Dtype::kBF16, {c.vocab_size, c.rank});
    out->successor = tensors.Get(selector + "successor_codebook", Dtype::kBF16,
                                 {c.vocab_size, c.rank});
    for (std::uint32_t i = 0; i < c.num_layers; ++i) {
      const std::string layer = "layers." + std::to_string(i) + ".";
      const std::string attn = layer + "self_attn.";
      const std::string mlp = layer + "mlp.";
      const auto conv = [&](const std::string& name) -> DraftConv {
        return {.base = tensors.Get(layer + name + ".base_kernel", Dtype::kBF16,
                                    {2, kConvTaps, hidden}),
                .projection = tensors.Get(
                    layer + name + ".kernel_projection.weight", Dtype::kBF16,
                    {std::uint64_t{2} * kConvTaps * c.ConvGroups(), hidden})};
      };
      out->layers.push_back({
          .q = tensors.Packed(attn + "q_proj", c.QDim(), c.hidden_size),
          .k = tensors.Packed(attn + "k_proj", c.KvDim(), c.hidden_size),
          .v = tensors.Packed(attn + "v_proj", c.KvDim(), c.hidden_size),
          .o = tensors.Packed(attn + "o_proj", c.hidden_size, c.QDim()),
          .ffn_gate =
              tensors.Packed(mlp + "gate_proj", c.ffn_size, c.hidden_size),
          .ffn_up = tensors.Packed(mlp + "up_proj", c.ffn_size, c.hidden_size),
          .ffn_down =
              tensors.Packed(mlp + "down_proj", c.hidden_size, c.ffn_size),
          .attn_conv = conv("attention_conv"),
          .ffn_conv = conv("mlp_conv"),
          .attn_norm =
              tensors.Norm(layer + "input_layernorm", c.hidden_size, 0.0F),
          .ffn_norm = tensors.Norm(layer + "post_attention_layernorm",
                                   c.hidden_size, 0.0F),
          .q_norm = tensors.Norm(attn + "q_norm", c.head_dim, 0.0F),
          .k_norm = tensors.Norm(attn + "k_norm", c.head_dim, 0.0F),
      });
    }
    out->config = std::move(*config);
    return out;
  } catch (const std::exception& failure) {
    if (error != nullptr)
      *error = std::string("drafter: ") + failure.what();
    return nullptr;
  }
}

}  // namespace gufo::models::muse_glimmer
