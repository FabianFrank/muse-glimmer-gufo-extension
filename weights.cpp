#include "weights.hpp"

#include <bit>
#include <cstring>
#include <exception>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <gufo/ext/safetensors.hpp>
#include <initializer_list>
#include <iterator>
#include <map>
#include <span>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace gufo::models::muse_glimmer {
namespace {

using safetensors::Dtype;

struct Entry {
  const std::uint8_t* data;
  Dtype dtype;
  std::vector<std::uint64_t> shape;
};

class Tensors {
public:
  Tensors(const std::filesystem::path& directory,
          std::vector<platform::ReadOnlyMappedFile>* shards) {
    const auto index_path = directory / "model.safetensors.index.json";
    std::ifstream file(index_path, std::ios::binary);
    if (!file)
      throw std::runtime_error("cannot read " + index_path.string());
    const std::string text{std::istreambuf_iterator<char>(file), {}};
    const json::Value index = json::parse(text);
    const json::Value* map = index.find("weight_map");
    if (map == nullptr || !map->is_object())
      throw std::runtime_error(index_path.string() + ": no weight_map");

    std::map<std::string, std::size_t> names;  // shard -> tensors expected
    for (const auto& [tensor, shard] : map->members())
      ++names[shard.str()];
    for (const auto& [name, expected] : names) {
      // A shard is a file of this directory, never a path out of it.
      if (name.empty() || std::filesystem::path(name).filename() != name)
        throw std::runtime_error("invalid shard name \"" + name + "\"");
      std::string error;
      auto mapped =
          platform::ReadOnlyMappedFile::Open(directory / name, &error);
      if (!mapped.valid())
        throw std::runtime_error(name + ": " + error);
      const auto header = safetensors::Parse(
          std::as_bytes(std::span(mapped.data(), mapped.size())));
      for (const auto& tensor : header.tensors) {
        const json::Value* owner = map->find(tensor.name);
        if (owner == nullptr || owner->str() != name)
          throw std::runtime_error(name + ": " + tensor.name +
                                   " does not match the index");
        entries_.emplace(
            tensor.name,
            Entry{mapped.data() + header.payload_offset + tensor.begin,
                  tensor.dtype, tensor.shape});
      }
      if (header.tensors.size() != expected)
        throw std::runtime_error(name + ": tensors of the index are missing");
      shards->push_back(std::move(mapped));
    }
  }

  [[nodiscard]] const std::uint8_t* Get(
      const std::string& name, Dtype dtype,
      std::initializer_list<std::uint64_t> shape) const {
    const auto found = entries_.find(name);
    if (found == entries_.end())
      throw std::runtime_error("missing tensor " + name);
    const Entry& entry = found->second;
    if (entry.dtype != dtype || entry.shape != std::vector(shape))
      throw std::runtime_error("tensor " + name +
                               " has an unexpected type or shape");
    return entry.data;
  }

  [[nodiscard]] PackedMatrix Packed(const std::string& name, std::uint32_t rows,
                                    std::uint32_t cols) const {
    const std::uint64_t groups = cols / kGroupSize;
    return {
        .rows = rows,
        .cols = cols,
        .codes = Get(name + ".weight_packed", Dtype::kU8, {rows, cols / 2}),
        .scale = Get(name + ".weight_scale", Dtype::kF16, {rows, groups}),
        .offset = Get(name + ".weight_offset", Dtype::kF16, {rows, groups})};
  }

  [[nodiscard]] std::vector<float> Norm(const std::string& name,
                                        std::uint32_t size, float shift) const {
    const std::uint8_t* data = Get(name + ".weight", Dtype::kBF16, {size});
    std::vector<float> out(size);
    for (std::uint32_t i = 0; i < size; ++i) {
      std::uint16_t bits;
      std::memcpy(&bits, data + 2 * std::size_t{i}, 2);
      out[i] = std::bit_cast<float>(std::uint32_t{bits} << 16U) + shift;
    }
    return out;
  }

private:
  std::unordered_map<std::string, Entry> entries_;
};

}  // namespace

std::unique_ptr<ModelWeights> ModelWeights::Open(
    const std::filesystem::path& directory, std::string* error) {
  auto config = Config::FromDirectory(directory, error);
  if (!config)
    return nullptr;
  try {
    std::unique_ptr<ModelWeights> model(new ModelWeights());
    const Tensors tensors(directory, &model->shards_);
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
