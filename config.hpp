#ifndef GUFO_MODELS_MUSE_GLIMMER_CONFIG_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_CONFIG_HPP_

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::core {
class GgufReader;
}

namespace gufo::models::muse_glimmer {

/// Weights of one scale and offset in the packed INT4 format.
inline constexpr std::uint32_t kGroupSize = 256;

/// Text architecture, read from `config.json`. The comments give the 30B
/// values.
struct Config {
  std::uint32_t num_layers{0};        ///< 52
  std::uint32_t hidden_size{0};       ///< 6656
  std::uint32_t ffn_size{0};          ///< 19968
  std::uint32_t num_heads{0};         ///< 32
  std::uint32_t num_kv_heads{0};      ///< 2
  std::uint32_t head_dim{0};          ///< 128
  std::uint32_t vocab_size{0};        ///< 202048
  std::uint32_t context_length{0};    ///< 1048576
  std::uint32_t sliding_window{0};    ///< 2048 keys, including the query.
  float rms_eps{0.0F};                ///< 1e-5; pre-norms, QK and embeddings
  float post_norm_eps{0.0F};          ///< 1e-8
  float qk_scale{0.0F};               ///< 3.87, applied to the normed query
  float output_multiplier{0.0F};      ///< Scales the logits before the cap.
  float final_logit_softcap{0.0F};    ///< 20
  std::vector<std::uint8_t> sliding;  ///< Per layer: 1 sliding, 0 global.
  /// Per layer; zero on global layers, which have no position encoding.
  std::vector<float> rope_theta;
  /// Rotary pairs are components (2i, 2i + 1) of a head instead of (i, i + 64):
  /// the GGUF order. False for the INT4 directory.
  bool interleaved_rope{false};
  /// Meta's trained rounding applies: INT8 activations, INT4 global keys and
  /// values. False for GGUF files, whose weights were not trained with it.
  bool qat_rounding{true};

  [[nodiscard]] bool IsSliding(std::uint32_t layer) const noexcept {
    return sliding[layer] != 0;
  }
  [[nodiscard]] std::uint32_t QDim() const noexcept {
    return num_heads * head_dim;
  }
  [[nodiscard]] std::uint32_t KvDim() const noexcept {
    return num_kv_heads * head_dim;
  }

  /// Parses the text of a `config.json` whose weights are packed INT4.
  /// Anything this runtime does not implement is an error.
  [[nodiscard]] static std::optional<Config> Parse(std::string_view json,
                                                   std::string* error);
  [[nodiscard]] static std::optional<Config> FromDirectory(
      const std::filesystem::path& directory, std::string* error);
  /// Reads the `muse-glimmer.*` keys of a GGUF file. Its norm gains hold the
  /// implicit 1 and the query scale, so `qk_scale` is 1.
  [[nodiscard]] static std::optional<Config> FromGguf(
      const core::GgufReader& reader, std::string* error);
};

}  // namespace gufo::models::muse_glimmer

#endif  // GUFO_MODELS_MUSE_GLIMMER_CONFIG_HPP_
