#include "config.hpp"

#include <cmath>
#include <exception>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iterator>
#include <limits>
#include <stdexcept>

namespace gufo::models::muse_glimmer {
namespace {

const json::Value& Member(const json::Value& object, const char* key) {
  const json::Value* value = object.find(key);
  if (value == nullptr)
    throw std::runtime_error(std::string("missing ") + key);
  return *value;
}

std::uint32_t Positive(const json::Value& object, const char* key) {
  const std::size_t value = Member(object, key).as_size(0);
  if (value == 0 || value > std::numeric_limits<std::int32_t>::max())
    throw std::runtime_error(std::string(key) + " is not a positive integer");
  return static_cast<std::uint32_t>(value);
}

float PositiveReal(const json::Value& object, const char* key) {
  const double value = Member(object, key).as_double(0.0);
  if (!std::isfinite(value) || value <= 0.0)
    throw std::runtime_error(std::string(key) + " is not a positive number");
  return static_cast<float>(value);
}

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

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

}  // namespace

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
