#ifndef GUFO_MODELS_MUSE_GLIMMER_TESTS_TINY_MODEL_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_TESTS_TINY_MODEL_HPP_

#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace gufo::models::muse_glimmer::test {

inline constexpr const char* kTinyConfig = R"({
  "model_type": "muse_glimmer",
  "quantization_config": {"quant_method": "fractional_q4", "format": "packed",
                          "bits": 4, "group_size": 256},
  "text_config": {
    "num_hidden_layers": 4, "hidden_size": 512, "intermediate_size": 1024,
    "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128,
    "vocab_size": 16, "max_position_embeddings": 64, "sliding_window": 3,
    "rms_norm_eps": 1e-05, "post_norm_eps": 1e-08, "qk_scale_factor": 3.87,
    "output_multiplier": 0.2, "final_logit_softcapping": 20.0,
    "hidden_activation": "silu", "attention_bias": false,
    "tie_word_embeddings": false,
    "layer_types": ["sliding_attention", "sliding_attention",
                    "sliding_attention", "full_attention"],
    "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0]
  }
})";

/// A temporary directory of random tensors, removed on destruction.
class TinyFiles {
public:
  explicit TinyFiles(unsigned seed) : random_(seed) {
    static int counter = 0;
    path = std::filesystem::temp_directory_path() /
           ("muse_glimmer_test_" + std::to_string(::getpid()) + "_" +
            std::to_string(counter++));
    std::filesystem::create_directories(path);
  }
  ~TinyFiles() {
    std::error_code ignored;
    std::filesystem::remove_all(path, ignored);
  }
  TinyFiles(const TinyFiles&) = delete;
  TinyFiles& operator=(const TinyFiles&) = delete;

  std::filesystem::path path;

protected:
  struct Tensor {
    std::string name, dtype, shape;
    std::vector<std::uint8_t> bytes;
  };

  void Halves(const std::string& name, int rows, int groups,
              std::uint16_t base) {
    std::vector<std::uint8_t> bytes(std::size_t(rows) * groups * 2);
    for (std::size_t i = 0; i < bytes.size(); i += 2) {
      const auto value = std::uint16_t(base + (random_() & 0xFFU));
      std::memcpy(&bytes[i], &value, 2);
    }
    tensors_.push_back({name, "F16", Shape(rows, groups), std::move(bytes)});
  }
  void Matrix(const std::string& name, int rows, int cols) {
    std::vector<std::uint8_t> codes(std::size_t(rows) * cols / 2);
    for (auto& code : codes)
      code = std::uint8_t(random_());
    tensors_.push_back({name + ".weight_packed", "U8", Shape(rows, cols / 2),
                        std::move(codes)});
    Halves(name + ".weight_scale", rows, cols / 256, 0x2000);   // ~0.008
    Halves(name + ".weight_offset", rows, cols / 256, 0xC780);  // ~-7.5
  }
  void Norm(const std::string& name, int size = 512) {
    std::vector<std::uint8_t> bytes(std::size_t(size) * 2);
    for (std::size_t i = 0; i < bytes.size(); i += 2) {
      const auto value = std::uint16_t(0x3F00 + (random_() & 0x3FU));  // ~0.5
      std::memcpy(&bytes[i], &value, 2);
    }
    tensors_.push_back({name + ".weight", "BF16",
                        "[" + std::to_string(size) + "]", std::move(bytes)});
  }
  /// Random bfloat16 values of magnitude 2^-exponent to 2^(1 - exponent).
  void Brain(const std::string& name, const std::string& shape,
             std::size_t count, int exponent) {
    std::vector<std::uint8_t> bytes(count * 2);
    for (std::size_t i = 0; i < bytes.size(); i += 2) {
      const auto random = random_();
      const auto value =
          std::uint16_t((random & 0x807FU) | unsigned(127 - exponent) << 7U);
      std::memcpy(&bytes[i], &value, 2);
    }
    tensors_.push_back({name, "BF16", shape, std::move(bytes)});
  }
  static std::string Shape(int rows, int cols) {
    return "[" + std::to_string(rows) + "," + std::to_string(cols) + "]";
  }
  void Write(const char* config, const std::string& omit) {
    std::string header = "{";
    std::string map;
    std::size_t at = 0;
    for (const auto& tensor : tensors_) {
      if (tensor.name == omit)
        continue;
      const char* comma = at == 0 ? "" : ",";
      header += comma + ("\"" + tensor.name) + "\":{\"dtype\":\"" +
                tensor.dtype + "\",\"shape\":" + tensor.shape +
                ",\"data_offsets\":[" + std::to_string(at) + "," +
                std::to_string(at + tensor.bytes.size()) + "]}";
      map += comma + ("\"" + tensor.name) + "\":\"model.safetensors\"";
      at += tensor.bytes.size();
    }
    header += "}";
    std::ofstream file(path / "model.safetensors", std::ios::binary);
    const std::uint64_t size = header.size();
    file.write(reinterpret_cast<const char*>(&size), 8);
    file << header;
    for (const auto& tensor : tensors_) {
      if (tensor.name != omit)
        file.write(reinterpret_cast<const char*>(tensor.bytes.data()),
                   std::streamsize(tensor.bytes.size()));
    }
    std::ofstream(path / "model.safetensors.index.json")
        << "{\"weight_map\":{" << map << "}}";
    std::ofstream(path / "config.json") << config;
  }

  std::mt19937 random_;
  std::vector<Tensor> tensors_;
};

/// A random model of kTinyConfig.
class TinyModel : public TinyFiles {
public:
  /// Leaves out the tensor named `omit`.
  explicit TinyModel(const std::string& omit = {}) : TinyFiles(7) {
    Matrix("model.language_model.embed_tokens", 16, 512);
    Matrix("lm_head", 16, 512);
    Norm("model.language_model.norm");
    for (int i = 0; i < 4; ++i) {
      const std::string layer =
          "model.language_model.layers." + std::to_string(i) + ".";
      Matrix(layer + "self_attn.q_proj", 4096, 512);
      Matrix(layer + "self_attn.k_proj", 256, 512);
      Matrix(layer + "self_attn.v_proj", 256, 512);
      Matrix(layer + "self_attn.gate_proj", 4096, 512);
      Matrix(layer + "self_attn.o_proj", 512, 4096);
      Matrix(layer + "mlp.gate_proj", 1024, 512);
      Matrix(layer + "mlp.up_proj", 1024, 512);
      Matrix(layer + "mlp.down_proj", 512, 1024);
      for (const char* norm :
           {"input_layernorm", "post_attention_layernorm",
            "pre_feedforward_layernorm", "post_feedforward_layernorm"})
        Norm(layer + norm);
    }
    Write(kTinyConfig, omit);
  }
};

inline constexpr const char* kTinyDraftConfig = R"({
  "architectures": ["DFlash2DraftModel"],
  "quantization_config": {"quant_method": "fractional_q4", "format": "packed",
                          "bits": 4, "group_size": 256},
  "num_hidden_layers": 2, "hidden_size": 512, "intermediate_size": 1024,
  "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
  "vocab_size": 16, "sliding_window": 40, "rms_norm_eps": 1e-05,
  "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
  "hidden_act": "silu", "attention_bias": false, "num_target_layers": 4,
  "layer_types": ["sliding_attention", "sliding_attention"],
  "dflash_config": {"block_size": 16, "mask_token_id": 15,
                    "target_layer_ids": [0, 1, 3], "conv_kernel_size": 2,
                    "conv_group_size": 16, "selector_rank": 32,
                    "selector_top_k": 16}
})";

/// A random drafter for TinyModel.
class TinyDraft : public TinyFiles {
public:
  explicit TinyDraft(const std::string& omit = {}) : TinyFiles(11) {
    Matrix("fc", 512, 3 * 512);
    Norm("hidden_norm");
    Norm("norm");
    const std::string selector = "candidate_selector.";
    Brain(selector + "hidden_projection.weight", "[32,512]", 32 * 512, 4);
    Brain(selector + "predecessor_codebook", "[16,32]", 16 * 32, 1);
    Brain(selector + "successor_codebook", "[16,32]", 16 * 32, 1);
    for (int i = 0; i < 2; ++i) {
      const std::string layer = "layers." + std::to_string(i) + ".";
      Matrix(layer + "self_attn.q_proj", 4096, 512);
      Matrix(layer + "self_attn.k_proj", 1024, 512);
      Matrix(layer + "self_attn.v_proj", 1024, 512);
      Matrix(layer + "self_attn.o_proj", 512, 4096);
      Matrix(layer + "mlp.gate_proj", 1024, 512);
      Matrix(layer + "mlp.up_proj", 1024, 512);
      Matrix(layer + "mlp.down_proj", 512, 1024);
      Norm(layer + "input_layernorm");
      Norm(layer + "post_attention_layernorm");
      Norm(layer + "self_attn.q_norm", 128);
      Norm(layer + "self_attn.k_norm", 128);
      for (const char* conv : {"attention_conv", "mlp_conv"}) {
        Brain(layer + conv + ".base_kernel", "[2,2,512]", 4 * 512, 1);
        Brain(layer + conv + ".kernel_projection.weight", "[128,512]",
              128 * 512, 6);
      }
    }
    Write(kTinyDraftConfig, omit);
  }
};

}  // namespace gufo::models::muse_glimmer::test

#endif  // GUFO_MODELS_MUSE_GLIMMER_TESTS_TINY_MODEL_HPP_
