#include "config.hpp"

#include <cmath>
#include <exception>
#include <fstream>
#include <gufo/ext/gguf_reader.hpp>
#include <iterator>
#include <limits>
#include <variant>

#include "json_fields.hpp"

namespace gufo::models::muse_glimmer {
namespace {

Config ParseOrThrow(std::string_view text) {
  const json::Value root = json::parse(text);
  Require(root.member_str("model_type") == "muse_glimmer",
          "model_type is not muse_glimmer");
  const json::Value& quant = Member(root, "quantization_config");
  Require(quant.member_str("quant_method") == "fractional_q4" &&
              quant.member_str("format") == "packed" &&
              quant.member_size("bits") == 4 &&
              quant.member_size("group_size") == kGroupSize,
          "weights are not packed INT4 with groups of 256 "
          "(use the Muse-Glimmer-1.5-30B-INT4 repository)");

  const json::Value& t = Member(root, "text_config");
  Config c;
  c.num_layers = Positive(t, "num_hidden_layers");
  c.hidden_size = Positive(t, "hidden_size");
  c.ffn_size = Positive(t, "intermediate_size");
  c.num_heads = Positive(t, "num_attention_heads");
  c.num_kv_heads = Positive(t, "num_key_value_heads");
  c.head_dim = Positive(t, "head_dim");
  c.vocab_size = Positive(t, "vocab_size");
  c.context_length = Positive(t, "max_position_embeddings");
  c.sliding_window = Positive(t, "sliding_window");
  c.rms_eps = PositiveReal(t, "rms_norm_eps");
  c.post_norm_eps = PositiveReal(t, "post_norm_eps");
  c.qk_scale = PositiveReal(t, "qk_scale_factor");
  c.output_multiplier = PositiveReal(t, "output_multiplier");
  c.final_logit_softcap = PositiveReal(t, "final_logit_softcapping");

  Require(t.member_str("hidden_activation") == "silu",
          "hidden_activation is not silu");
  Require(!Member(t, "attention_bias").as_bool(true),
          "attention biases are not supported");
  Require(!Member(t, "tie_word_embeddings").as_bool(true),
          "tied embeddings are not supported");
  Require(c.num_heads % c.num_kv_heads == 0,
          "attention heads are not a multiple of the KV heads");
  Require(c.head_dim % 2 == 0, "head_dim is odd");
  Require(c.hidden_size % kGroupSize == 0 && c.ffn_size % kGroupSize == 0 &&
              c.QDim() % kGroupSize == 0,
          "a projection width is not a multiple of the group size");

  const auto& types = Member(t, "layer_types").items();
  const auto& thetas = Member(t, "layer_rope_theta").items();
  Require(types.size() == c.num_layers && thetas.size() == c.num_layers,
          "layer_types or layer_rope_theta does not cover every layer");
  for (std::uint32_t i = 0; i < c.num_layers; ++i) {
    const bool sliding = types[i].str() == "sliding_attention";
    Require(sliding || types[i].str() == "full_attention",
            "unknown attention type in layer_types");
    const double theta = thetas[i].as_double(-1.0);
    Require(sliding ? theta > 0.0 : theta == 0.0,
            "only sliding layers may use rotary positions");
    c.sliding.push_back(sliding ? 1 : 0);
    c.rope_theta.push_back(static_cast<float>(theta));
  }
  return c;
}

std::uint32_t GgufCount(const core::GgufReader& reader,
                        const std::string& key) {
  const auto value = reader.GetMetadataUint32(key);
  if (!value || *value == 0 ||
      *value > std::numeric_limits<std::int32_t>::max())
    throw std::runtime_error(key + " is missing or not a positive integer");
  return *value;
}

float GgufReal(const core::GgufReader& reader, const std::string& key) {
  const auto value = reader.GetMetadataFloat32(key);
  if (!value || !std::isfinite(*value) || *value <= 0.0F)
    throw std::runtime_error(key + " is missing or not a positive number");
  return *value;
}

/// The flags of a boolean array, which the reader keeps as integers.
std::vector<bool> GgufFlags(const core::GgufReader& reader,
                            const std::string& key) {
  const auto* meta = reader.FindMetadata(key);
  std::vector<bool> out;
  if (meta != nullptr) {
    if (const auto* values =
            std::get_if<std::vector<std::uint64_t>>(&meta->value)) {
      for (const auto value : *values)
        out.push_back(value != 0);
    } else if (const auto* signeds =
                   std::get_if<std::vector<std::int64_t>>(&meta->value)) {
      for (const auto value : *signeds)
        out.push_back(value != 0);
    }
  }
  return out;
}

Config FromGgufOrThrow(const core::GgufReader& reader) {
  constexpr std::string_view kPrefix = "muse-glimmer";
  Require(reader.GetMetadataString("general.architecture") == kPrefix,
          "general.architecture is not muse-glimmer");
  const auto key = [&](const char* name) {
    return std::string(kPrefix) + "." + name;
  };
  Config c;
  c.num_layers = GgufCount(reader, key("block_count"));
  c.hidden_size = GgufCount(reader, key("embedding_length"));
  c.ffn_size = GgufCount(reader, key("feed_forward_length"));
  c.num_heads = GgufCount(reader, key("attention.head_count"));
  c.num_kv_heads = GgufCount(reader, key("attention.head_count_kv"));
  c.head_dim = GgufCount(reader, key("attention.key_length"));
  Require(GgufCount(reader, key("attention.value_length")) == c.head_dim,
          "key and value lengths differ");
  Require(reader.GetMetadataUint32(key("rope.dimension_count"))
                  .value_or(c.head_dim) == c.head_dim,
          "partial rotary embeddings are not supported");
  c.vocab_size =
      reader.GetMetadataUint32(key("vocab_size"))
          .value_or(static_cast<std::uint32_t>(
              reader.GetMetadataStringArray("tokenizer.ggml.tokens").size()));
  Require(c.vocab_size > 0, "the vocabulary is empty");
  c.context_length = GgufCount(reader, key("context_length"));
  c.sliding_window = GgufCount(reader, key("attention.sliding_window"));
  c.rms_eps = GgufReal(reader, key("attention.layer_norm_rms_epsilon"));
  c.post_norm_eps = 1e-8F;
  c.qk_scale = 1.0F;
  c.output_multiplier = GgufReal(reader, key("logit_scale"));
  c.final_logit_softcap = GgufReal(reader, key("final_logit_softcapping"));
  c.interleaved_rope = true;
  c.qat_rounding = false;

  Require(c.num_heads % c.num_kv_heads == 0,
          "attention heads are not a multiple of the KV heads");
  Require(c.head_dim % 2 == 0, "head_dim is odd");
  Require(c.hidden_size % kGroupSize == 0 && c.ffn_size % kGroupSize == 0 &&
              c.QDim() % kGroupSize == 0,
          "a projection width is not a multiple of 256");
  const auto flags = GgufFlags(reader, key("attention.sliding_window_pattern"));
  Require(flags.size() == c.num_layers,
          "sliding_window_pattern does not cover every layer");
  const float sliding_theta =
      reader.GetMetadataFloat32(key("rope.freq_base_swa"))
          .value_or(GgufReal(reader, key("rope.freq_base")));
  for (std::uint32_t i = 0; i < c.num_layers; ++i) {
    c.sliding.push_back(flags[i] ? 1 : 0);
    c.rope_theta.push_back(flags[i] ? sliding_theta : 0.0F);
  }
  return c;
}

}  // namespace

std::optional<Config> Config::FromGguf(const core::GgufReader& reader,
                                       std::string* error) {
  try {
    return FromGgufOrThrow(reader);
  } catch (const std::exception& failure) {
    if (error != nullptr)
      *error = std::string("gguf: ") + failure.what();
    return std::nullopt;
  }
}

std::optional<Config> Config::Parse(std::string_view json, std::string* error) {
  try {
    return ParseOrThrow(json);
  } catch (const std::exception& failure) {
    if (error != nullptr)
      *error = std::string("config.json: ") + failure.what();
    return std::nullopt;
  }
}

std::optional<Config> Config::FromDirectory(
    const std::filesystem::path& directory, std::string* error) {
  std::ifstream file(directory / "config.json", std::ios::binary);
  if (!file) {
    if (error != nullptr)
      *error = "cannot read " + (directory / "config.json").string();
    return std::nullopt;
  }
  const std::string text{std::istreambuf_iterator<char>(file), {}};
  return Parse(text, error);
}

}  // namespace gufo::models::muse_glimmer
