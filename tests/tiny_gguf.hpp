#ifndef GUFO_MODELS_MUSE_GLIMMER_TESTS_TINY_GGUF_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_TESTS_TINY_GGUF_HPP_

// A random GGUF model of the shape of tiny_model.hpp's, for tests of the
// GGUF path that need no checkpoint.
#include <cstdint>
#include <cstring>
#include <gufo/ext/gguf_reader.hpp>
#include <span>
#include <string>
#include <vector>

#include "tiny_model.hpp"

namespace gufo::models::muse_glimmer::test {

/// Bytes of one row of `cols` values and where the binary16 scale of its first
/// block sits (-1 without one).
struct GgmlLayout {
  std::size_t block_elements;
  std::size_t block_bytes;
  int scale_offset;
  int second_scale_offset;  ///< Q4_K's and Q5_K's minimum
};

inline GgmlLayout LayoutOf(core::GgmlType type) {
  using core::GgmlType;
  switch (type) {
    case GgmlType::kF32:
      return {1, 4, -1, -1};
    case GgmlType::kF16:
    case GgmlType::kBF16:
      return {1, 2, -1, -1};
    case GgmlType::kQ4_0:
    case GgmlType::kIQ4_NL:
      return {32, 18, 0, -1};
    case GgmlType::kQ8_0:
      return {32, 34, 0, -1};
    case GgmlType::kIQ3_S:
      return {256, 110, 0, -1};
    case GgmlType::kQ2_K:
      return {256, 84, 80, 82};
    case GgmlType::kQ4_K:
      return {256, 144, 0, 2};
    case GgmlType::kQ5_K:
      return {256, 176, 0, 2};
    case GgmlType::kQ6_K:
      return {256, 210, 208, -1};
    case GgmlType::kIQ4_XS:
      return {256, 136, 0, -1};
    default:
      return {0, 0, -1, -1};
  }
}

class TinyGguf : public TinyFiles {
public:
  /// Matrix `n` is stored as types[n % types.size()].
  explicit TinyGguf(std::span<const core::GgmlType> types, unsigned seed = 13)
      : TinyFiles(seed), types_(types.begin(), types.end()) {
    Add("token_embd.weight", 16, 512);
    Add("output.weight", 16, 512);
    Floats("output_norm.weight", 512, 1.5F);
    for (int i = 0; i < 4; ++i) {
      const std::string blk = "blk." + std::to_string(i) + ".";
      Add(blk + "attn_q.weight", 4096, 512);
      Add(blk + "attn_k.weight", 256, 512);
      Add(blk + "attn_v.weight", 256, 512);
      Add(blk + "attn_gate.weight", 4096, 512);
      Add(blk + "attn_output.weight", 512, 4096);
      Add(blk + "ffn_gate.weight", 1024, 512);
      Add(blk + "ffn_up.weight", 1024, 512);
      Add(blk + "ffn_down.weight", 512, 1024);
      for (const char* norm :
           {"attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"})
        Floats(blk + norm + ".weight", 512, 1.5F);
      Floats(blk + "attn_q_norm.weight", 128, 3.87F);
      Floats(blk + "attn_k_norm.weight", 128, 1.0F);
    }
    file = path / "model.gguf";
    Write();
  }

  std::filesystem::path file;

private:
  struct GgufTensor {
    std::string name;
    std::vector<std::uint64_t> dims;
    core::GgmlType type;
    std::vector<std::uint8_t> bytes;
  };

  void Add(const std::string& name, int rows, int cols) {
    const core::GgmlType type = types_[next_++ % types_.size()];
    const GgmlLayout layout = LayoutOf(type);
    const std::size_t blocks = std::size_t(rows) * cols / layout.block_elements;
    std::vector<std::uint8_t> bytes(blocks * layout.block_bytes);
    for (auto& byte : bytes)
      byte = std::uint8_t(random_());
    for (std::size_t b = 0; b < blocks && layout.scale_offset >= 0; ++b) {
      std::uint8_t* block = bytes.data() + b * layout.block_bytes;
      // Finite binary16 scales of about 1e-3 to 3e-3.
      for (const int at : {layout.scale_offset, layout.second_scale_offset}) {
        if (at < 0)
          continue;
        const auto value = std::uint16_t(0x1400 + (random_() & 0xFFU));
        std::memcpy(block + at, &value, 2);
      }
    }
    if (type == core::GgmlType::kF32 || type == core::GgmlType::kF16 ||
        type == core::GgmlType::kBF16) {
      // Small finite values.
      for (std::size_t i = 0; i + layout.block_bytes <= bytes.size();
           i += layout.block_bytes) {
        if (type == core::GgmlType::kF32) {
          const float value = float(int(random_() & 0xFFU) - 128) / 1024.0F;
          std::memcpy(&bytes[i], &value, 4);
        } else {
          // 2^-8 .. 2^-7 in magnitude, either sign.
          const std::uint16_t value =
              type == core::GgmlType::kBF16
                  ? std::uint16_t(0x3B80 + (random_() & 0x7FU) +
                                  ((random_() & 1U) << 15U))
                  : std::uint16_t(0x1C00 + (random_() & 0x3FFU) +
                                  ((random_() & 1U) << 15U));
          std::memcpy(&bytes[i], &value, 2);
        }
      }
    }
    tensors_gguf_.push_back({name,
                             {std::uint64_t(cols), std::uint64_t(rows)},
                             type,
                             std::move(bytes)});
  }

  void Floats(const std::string& name, int size, float base) {
    std::vector<std::uint8_t> bytes(std::size_t(size) * 4);
    for (int i = 0; i < size; ++i) {
      const float value = base * (1.0F + float(random_() & 0x3FU) / 256.0F);
      std::memcpy(&bytes[std::size_t(i) * 4], &value, 4);
    }
    tensors_gguf_.push_back(
        {name, {std::uint64_t(size)}, core::GgmlType::kF32, std::move(bytes)});
  }

  template<typename T>
  static void Put(std::vector<std::uint8_t>* out, T value) {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(&value);
    out->insert(out->end(), bytes, bytes + sizeof(T));
  }
  static void PutString(std::vector<std::uint8_t>* out,
                        const std::string& text) {
    Put<std::uint64_t>(out, text.size());
    out->insert(out->end(), text.begin(), text.end());
  }
  static void Key(std::vector<std::uint8_t>* out, const std::string& key,
                  std::uint32_t type) {
    PutString(out, key);
    Put<std::uint32_t>(out, type);
  }

  void Write() {
    std::vector<std::uint8_t> head;
    const std::string p = "muse-glimmer.";
    std::uint64_t count = 0;
    const auto text = [&](const std::string& key, const std::string& value) {
      Key(&head, key, 8);
      PutString(&head, value);
      ++count;
    };
    const auto u32 = [&](const std::string& key, std::uint32_t value) {
      Key(&head, key, 4);
      Put(&head, value);
      ++count;
    };
    const auto f32 = [&](const std::string& key, float value) {
      Key(&head, key, 6);
      Put(&head, value);
      ++count;
    };
    text("general.architecture", "muse-glimmer");
    u32(p + "block_count", 4);
    u32(p + "embedding_length", 512);
    u32(p + "feed_forward_length", 1024);
    u32(p + "attention.head_count", 32);
    u32(p + "attention.head_count_kv", 2);
    u32(p + "attention.key_length", 128);
    u32(p + "attention.value_length", 128);
    u32(p + "rope.dimension_count", 128);
    u32(p + "vocab_size", 16);
    u32(p + "context_length", 64);
    u32(p + "attention.sliding_window", 3);
    f32(p + "attention.layer_norm_rms_epsilon", 1e-5F);
    f32(p + "rope.freq_base", 500000.0F);
    f32(p + "rope.freq_base_swa", 500000.0F);
    f32(p + "logit_scale", 0.2F);
    f32(p + "final_logit_softcapping", 20.0F);
    Key(&head, p + "attention.sliding_window_pattern", 9);
    Put<std::uint32_t>(&head, 7);
    Put<std::uint64_t>(&head, 4);
    for (const std::uint8_t sliding : {1, 1, 1, 0})
      Put(&head, sliding);
    ++count;

    std::vector<std::uint8_t> infos;
    std::vector<std::uint8_t> data;
    for (const auto& tensor : tensors_gguf_) {
      while (data.size() % 32 != 0)
        data.push_back(0);
      PutString(&infos, tensor.name);
      Put<std::uint32_t>(&infos, std::uint32_t(tensor.dims.size()));
      for (const std::uint64_t dim : tensor.dims)
        Put(&infos, dim);
      Put<std::uint32_t>(&infos, std::uint32_t(tensor.type));
      Put<std::uint64_t>(&infos, data.size());
      data.insert(data.end(), tensor.bytes.begin(), tensor.bytes.end());
    }
    std::vector<std::uint8_t> out{'G', 'G', 'U', 'F'};
    Put<std::uint32_t>(&out, 3);
    Put<std::uint64_t>(&out, tensors_gguf_.size());
    Put<std::uint64_t>(&out, count);
    out.insert(out.end(), head.begin(), head.end());
    out.insert(out.end(), infos.begin(), infos.end());
    while (out.size() % 32 != 0)
      out.push_back(0);
    out.insert(out.end(), data.begin(), data.end());
    std::ofstream stream(file, std::ios::binary);
    stream.write(reinterpret_cast<const char*>(out.data()),
                 std::streamsize(out.size()));
  }

  std::vector<core::GgmlType> types_;
  std::size_t next_{0};
  std::vector<GgufTensor> tensors_gguf_;
};

}  // namespace gufo::models::muse_glimmer::test

#endif  // GUFO_MODELS_MUSE_GLIMMER_TESTS_TINY_GGUF_HPP_
