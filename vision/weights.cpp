#include "vision/weights.hpp"

#include <bit>
#include <cmath>
#include <cstring>
#include <exception>
#include <fstream>
#include <iterator>
#include <stdexcept>

#include "json_fields.hpp"
#include "tensor_files.hpp"

namespace gufo::models::muse_glimmer::vision {
namespace {

using safetensors::Dtype;

std::uint16_t Bits(const std::uint8_t* data, std::size_t index) {
  std::uint16_t bits;
  std::memcpy(&bits, data + 2 * index, 2);
  return bits;
}

float Brain(const std::uint8_t* data, std::size_t index) {
  return std::bit_cast<float>(std::uint32_t{Bits(data, index)} << 16U);
}

float Half(const std::uint8_t* data, std::size_t index) {
  const std::uint16_t bits = Bits(data, index);
  const int exponent = (bits >> 10U) & 0x1F;
  const auto fraction = static_cast<float>(bits & 0x3FFU);
  // A trained scale or minimum is never infinite; reading one as a large
  // number keeps this total.
  const float magnitude = exponent == 0
                              ? std::ldexp(fraction, -24)
                              : std::ldexp(fraction + 1024.0F, exponent - 25);
  return (bits & 0x8000U) != 0 ? -magnitude : magnitude;
}

/// To the nearest bfloat16, ties to even.
float RoundToBrain(float value) {
  const auto bits = std::bit_cast<std::uint32_t>(value);
  return std::bit_cast<float>((bits + 0x7FFFU + ((bits >> 16U) & 1U)) &
                              0xFFFF0000U);
}

std::optional<VisionConfig> ParseOrThrow(std::string_view text) {
  const json::Value root = json::parse(text);
  const json::Value* vision = root.find("vision_config");
  if (vision == nullptr || vision->is_null())
    return std::nullopt;
  const json::Value& v = *vision;
  const json::Value& t = Member(root, "text_config");
  VisionConfig c;
  c.num_layers = Positive(v, "num_hidden_layers");
  c.hidden_size = Positive(v, "hidden_size");
  c.ffn_size = Positive(v, "intermediate_size");
  c.num_heads = Positive(v, "num_attention_heads");
  c.patch_size = Positive(v, "patch_size");
  c.patch_temporal = Positive(v, "patch_temporal");
  c.merge_size = Positive(v, "merge_size");
  c.grid_side = Positive(v, "pos_emb_height");
  c.adapter_size = Positive(root, "projector_hidden_size");
  c.output_size = Positive(t, "hidden_size");
  c.norm_eps = PositiveReal(v, "layer_norm_eps");
  c.output_eps = PositiveReal(t, "rms_norm_eps");
  c.rope_theta = PositiveReal(Member(v, "rope_parameters"), "rope_theta");
  Require(Positive(v, "pos_emb_width") == c.grid_side,
          "the position table is not square");
  Require(v.member_str("hidden_act") == "gelu" &&
              root.member_str("projector_hidden_act") == "gelu",
          "the activation is not gelu");
  Require(c.hidden_size % c.num_heads == 0 && c.HeadDim() % 4 == 0 &&
              c.hidden_size % kVisionGroup == 0 &&
              c.ffn_size % kVisionGroup == 0,
          "unsupported dimensions");
  Require(c.MergedSize() == Positive(root, "out_hidden_size"),
          "out_hidden_size is not the merged patches' width");
  const auto& types = Member(v, "layer_types").items();
  Require(types.size() == c.num_layers,
          "layer_types does not cover every layer");
  for (const json::Value& type : types) {
    const bool full = type.str() == "full_attention";
    Require(full || type.str() == "window_attention",
            "unknown attention type in layer_types");
    c.full.push_back(full ? 1 : 0);
  }
  return c;
}

class Reader {
public:
  explicit Reader(const TensorFiles& tensors) : tensors_(tensors) {}

  [[nodiscard]] std::vector<float> Vector(const std::string& name,
                                          std::uint32_t size) const {
    const std::uint8_t* data = tensors_.Get(name, Dtype::kBF16, {size});
    std::vector<float> out(size);
    for (std::uint32_t i = 0; i < size; ++i)
      out[i] = Brain(data, i);
    return out;
  }
  [[nodiscard]] VisionNorm Norm(const std::string& name,
                                std::uint32_t size) const {
    return {Vector(name + ".weight", size), Vector(name + ".bias", size)};
  }
  [[nodiscard]] BrainMatrix Matrix(const std::string& name, std::uint32_t rows,
                                   std::uint32_t cols) const {
    return {rows, cols,
            tensors_.Get(name + ".weight", Dtype::kBF16, {rows, cols})};
  }
  /// 4-bit codes with a minimum, or INT8.
  [[nodiscard]] VisionLinear Linear(const std::string& name, std::uint32_t rows,
                                    std::uint32_t cols, bool int8) const {
    const std::uint64_t groups = cols / kVisionGroup;
    QuantizedMatrix m{.rows = rows, .cols = cols};
    if (int8) {
      m.codes = tensors_.Get(name + ".weight", Dtype::kI8, {rows, cols});
    } else {
      m.codes =
          tensors_.Get(name + ".weight_packed", Dtype::kU8, {rows, cols / 2});
      m.minimum =
          tensors_.Get(name + ".weight_min", Dtype::kF16, {rows, groups});
    }
    m.scale = tensors_.Get(name + ".weight_scale", Dtype::kF16, {rows, groups});
    return {m, Vector(name + ".bias", rows)};
  }

private:
  const TensorFiles& tensors_;
};

}  // namespace

std::optional<VisionConfig> VisionConfig::Parse(std::string_view json,
                                                std::string* error) {
  if (error != nullptr)
    error->clear();
  try {
    return ParseOrThrow(json);
  } catch (const std::exception& failure) {
    if (error != nullptr)
      *error = std::string("config.json, vision: ") + failure.what();
    return std::nullopt;
  }
}

void DecodeRow(const QuantizedMatrix& matrix, std::uint32_t row, float* out) {
  const std::size_t groups = matrix.cols / kVisionGroup;
  const bool nibbles = matrix.minimum != nullptr;
  const std::uint8_t* codes =
      matrix.codes + std::size_t{row} * matrix.cols / (nibbles ? 2 : 1);
  for (std::size_t g = 0; g < groups; ++g) {
    const float scale = Half(matrix.scale, row * groups + g);
    const float minimum =
        nibbles ? Half(matrix.minimum, row * groups + g) : 0.0F;
    for (std::size_t i = 0; i < kVisionGroup; ++i) {
      const std::size_t at = g * kVisionGroup + i;
      const int code =
          nibbles ? (codes[at / 2] >> (4 * (at % 2))) & 0x0F
                  : static_cast<int>(static_cast<std::int8_t>(codes[at]));
      *out++ = RoundToBrain(static_cast<float>(code) * scale + minimum);
    }
  }
}

void DecodeRow(const BrainMatrix& matrix, std::uint32_t row, float* out) {
  for (std::size_t i = 0; i < matrix.cols; ++i)
    out[i] = Brain(matrix.data, std::size_t{row} * matrix.cols + i);
}

std::unique_ptr<VisionWeights> VisionWeights::Open(
    const std::filesystem::path& directory, std::string* error) {
  std::string why;
  std::unique_ptr<VisionWeights> out(new VisionWeights());
  try {
    std::ifstream file(directory / "config.json", std::ios::binary);
    if (!file)
      throw std::runtime_error("cannot read " +
                               (directory / "config.json").string());
    const std::string text{std::istreambuf_iterator<char>(file), {}};
    auto config = VisionConfig::Parse(text, &why);
    if (config) {
      const VisionConfig& c = *config;
      const TensorFiles tensors(directory, &out->shards_);
      const Reader read(tensors);
      const std::string tower = "model.vision_tower.";
      const std::uint32_t values = c.PatchValues();
      const BrainMatrix frames =
          read.Matrix(tower + "patch_embedder.patch_embedding", c.hidden_size,
                      values * c.patch_temporal);
      out->patch.assign(std::size_t{c.hidden_size} * values, 0.0F);
      std::vector<float> row(frames.cols);
      for (std::uint32_t r = 0; r < frames.rows; ++r) {
        DecodeRow(frames, r, row.data());
        for (std::uint32_t i = 0; i < frames.cols; ++i)
          out->patch[std::size_t{r} * values + i % values] += row[i];
      }
      const BrainMatrix table =
          read.Matrix(tower + "patch_embedder.position_embedding_table",
                      c.grid_side * c.grid_side, c.hidden_size);
      out->positions.resize(std::size_t{table.rows} * table.cols);
      for (std::uint32_t r = 0; r < table.rows; ++r)
        DecodeRow(table, r,
                  out->positions.data() + std::size_t{r} * table.cols);
      out->norm_pre = read.Norm(tower + "ln_pre", c.hidden_size);
      out->norm_post = read.Norm(tower + "ln_post", c.hidden_size);
      for (std::uint32_t i = 0; i < c.num_layers; ++i) {
        const std::string layer = tower + "layers." + std::to_string(i) + ".";
        const std::uint32_t n = c.hidden_size;
        out->layers.push_back({
            .norm1 = read.Norm(layer + "norm1", n),
            .norm2 = read.Norm(layer + "norm2", n),
            .q = read.Linear(layer + "attn.q_proj", n, n, false),
            .k = read.Linear(layer + "attn.k_proj", n, n, false),
            .v = read.Linear(layer + "attn.v_proj", n, n, true),
            .o = read.Linear(layer + "attn.proj", n, n, false),
            .up = read.Linear(layer + "mlp.fc1", c.ffn_size, n, false),
            .down = read.Linear(layer + "mlp.fc2", n, c.ffn_size, true),
        });
      }
      out->adapter_in = read.Matrix("model.vision_adapter.fc1", c.adapter_size,
                                    c.MergedSize());
      out->adapter_out = read.Matrix("model.vision_adapter.fc2", c.adapter_size,
                                     c.adapter_size);
      out->projection =
          read.Matrix("model.vision_projection", c.output_size, c.adapter_size);
      out->config = std::move(*config);
      if (error != nullptr)
        error->clear();
      return out;
    }
  } catch (const std::exception& failure) {
    why = std::string("vision: ") + failure.what();
  }
  if (error != nullptr)
    *error = why;
  return nullptr;
}

}  // namespace gufo::models::muse_glimmer::vision
