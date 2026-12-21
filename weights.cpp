#include "weights.hpp"

#include <exception>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#include "tensor_files.hpp"

namespace gufo::models::muse_glimmer {
namespace {

using core::GgmlType;

bool HasTrailingOnes(std::span<const std::uint64_t> dims, std::size_t from) {
  for (std::size_t i = from; i < dims.size(); ++i) {
    if (dims[i] != 1)
      return false;
  }
  return true;
}

/// One 2-D tensor of a GGUF file, `rows` by `cols` (GGUF lists the reduction
/// dimension first, and quantizers may pad unused axes with 1).
GgmlMatrix Matrix(const core::GgufReader& reader, const std::string& name,
                  std::uint32_t rows, std::uint32_t cols) {
  const core::GgufTensorInfo* tensor = reader.FindTensor(name);
  if (tensor == nullptr)
    throw std::runtime_error("missing tensor " + name);
  if (!tensor->sized || tensor->dimensions.size() < 2 ||
      tensor->dimensions[0] != cols || tensor->dimensions[1] != rows ||
      !HasTrailingOnes(tensor->dimensions, 2))
    throw std::runtime_error("tensor " + name + " has an unexpected shape");
  if (!SupportedGgmlType(tensor->type))
    throw std::runtime_error("tensor " + name + " is stored as " +
                             std::string(core::ToString(tensor->type)) +
                             ", which is not supported");
  GgmlMatrix matrix{.rows = rows,
                    .cols = cols,
                    .type = tensor->type,
                    .data = static_cast<const std::uint8_t*>(tensor->data)};
  if (matrix.RowBytes() == 0 || matrix.SizeBytes() != tensor->size_bytes)
    throw std::runtime_error("tensor " + name + " has an unexpected size");
  return matrix;
}

/// A vector of floats; unlike the INT4 files' norms it needs no shift.
std::vector<float> Vector(const core::GgufReader& reader,
                          const std::string& name, std::uint32_t size) {
  const core::GgufTensorInfo* tensor = reader.FindTensor(name);
  if (tensor == nullptr)
    throw std::runtime_error("missing tensor " + name);
  if (!tensor->sized || tensor->dimensions.empty() ||
      tensor->dimensions[0] != size ||
      !HasTrailingOnes(tensor->dimensions, 1) ||
      (tensor->type != GgmlType::kF32 && tensor->type != GgmlType::kF16 &&
       tensor->type != GgmlType::kBF16))
    throw std::runtime_error("tensor " + name +
                             " has an unexpected type or shape");
  std::vector<float> out(size);
  if (!quant::DequantizeRow(tensor->type, tensor->data, out.data(), size))
    throw std::runtime_error("cannot read tensor " + name);
  return out;
}

}  // namespace

bool SupportedGgmlType(GgmlType type) noexcept {
  switch (type) {
    case GgmlType::kF32:
    case GgmlType::kF16:
    case GgmlType::kBF16:
    case GgmlType::kQ4_0:
    case GgmlType::kQ8_0:
    case GgmlType::kIQ4_NL:
    case GgmlType::kIQ3_S:
    case GgmlType::kQ4_K:
    case GgmlType::kQ5_K:
    case GgmlType::kQ6_K:
    case GgmlType::kIQ4_XS:
      return true;
    default:
      return false;
  }
}

std::unique_ptr<ModelWeights> ModelWeights::Open(
    const std::filesystem::path& path, std::string* error) {
  std::error_code ignored;
  if (std::filesystem::is_regular_file(path, ignored)) {
    try {
      std::unique_ptr<ModelWeights> model(new ModelWeights());
      model->gguf_ = core::GgufReader::OpenFile(path, error);
      if (!model->gguf_)
        return nullptr;
      const core::GgufReader& reader = *model->gguf_;
      auto config = Config::FromGguf(reader, error);
      if (!config)
        return nullptr;
      const Config& c = *config;
      model->ggml_embedding =
          Matrix(reader, "token_embd.weight", c.vocab_size, c.hidden_size);
      model->ggml_lm_head =
          Matrix(reader, "output.weight", c.vocab_size, c.hidden_size);
      model->output_norm = Vector(reader, "output_norm.weight", c.hidden_size);
      model->layers.reserve(c.num_layers);
      for (std::uint32_t i = 0; i < c.num_layers; ++i) {
        const std::string blk = "blk." + std::to_string(i) + ".";
        LayerWeights layer;
        layer.ggml = {
            .q = Matrix(reader, blk + "attn_q.weight", c.QDim(), c.hidden_size),
            .k =
                Matrix(reader, blk + "attn_k.weight", c.KvDim(), c.hidden_size),
            .v =
                Matrix(reader, blk + "attn_v.weight", c.KvDim(), c.hidden_size),
            .attn_gate = Matrix(reader, blk + "attn_gate.weight", c.QDim(),
                                c.hidden_size),
            .o = Matrix(reader, blk + "attn_output.weight", c.hidden_size,
                        c.QDim()),
            .ffn_gate = Matrix(reader, blk + "ffn_gate.weight", c.ffn_size,
                               c.hidden_size),
            .ffn_up = Matrix(reader, blk + "ffn_up.weight", c.ffn_size,
                             c.hidden_size),
            .ffn_down = Matrix(reader, blk + "ffn_down.weight", c.hidden_size,
                               c.ffn_size)};
        layer.attn_norm =
            Vector(reader, blk + "attn_norm.weight", c.hidden_size);
        layer.post_attn_norm =
            Vector(reader, blk + "post_attention_norm.weight", c.hidden_size);
        layer.ffn_norm = Vector(reader, blk + "ffn_norm.weight", c.hidden_size);
        layer.post_ffn_norm =
            Vector(reader, blk + "post_ffw_norm.weight", c.hidden_size);
        layer.q_norm = Vector(reader, blk + "attn_q_norm.weight", c.head_dim);
        layer.k_norm = Vector(reader, blk + "attn_k_norm.weight", c.head_dim);
        model->layers.push_back(std::move(layer));
      }
      model->config = std::move(*config);
      return model;
    } catch (const std::exception& failure) {
      if (error != nullptr)
        *error = failure.what();
      return nullptr;
    }
  }
  const std::filesystem::path& directory = path;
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
          .ggml = {},
          .q_norm = {},
          .k_norm = {},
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
