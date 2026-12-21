#ifndef GUFO_MODELS_MUSE_GLIMMER_TOKENIZER_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_TOKENIZER_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace gufo::core {
class GgufReader;
}

namespace gufo::models::muse_glimmer {

using TokenId = std::uint32_t;

/// The byte-level BPE tokenizer of a Hugging Face tokenizer.json. Encode
/// matches `tokenizers` without its post-processor (no implicit BOS).
class Tokenizer {
public:
  /// Null with `*error` set when the file is missing, malformed or describes
  /// another kind of tokenizer.
  [[nodiscard]] static std::unique_ptr<Tokenizer> FromDirectory(
      const std::filesystem::path& directory, std::string* error);
  [[nodiscard]] static std::unique_ptr<Tokenizer> Parse(std::string_view json,
                                                        std::string* error);
  /// The same tokenizer from a GGUF file's `tokenizer.ggml.*` keys: the
  /// "inkling2" pre-tokenizer and 2,048 control tokens at the end.
  [[nodiscard]] static std::unique_ptr<Tokenizer> FromGguf(
      const core::GgufReader& reader, std::string* error);

  /// With `parse_special`, the spellings of special tokens in `text` become
  /// those tokens; otherwise everything is text.
  [[nodiscard]] std::vector<TokenId> Encode(std::string_view text,
                                            bool parse_special = true) const;
  /// The bytes of a token, which may be part of a character. Special tokens
  /// give their spelling.
  [[nodiscard]] std::string_view Bytes(TokenId token) const;
  [[nodiscard]] std::string Decode(std::span<const TokenId> tokens) const;

  [[nodiscard]] std::size_t size() const noexcept { return bytes_.size(); }
  [[nodiscard]] std::optional<TokenId> FindSpecial(
      std::string_view spelling) const;

private:
  Tokenizer() = default;
  void EncodeText(std::string_view text, std::vector<TokenId>* out) const;
  void EncodePiece(std::string_view piece, std::vector<TokenId>* out) const;

  struct Hash {
    using is_transparent = void;
    std::size_t operator()(std::string_view text) const noexcept {
      return std::hash<std::string_view>{}(text);
    }
    std::size_t operator()(std::uint64_t pair) const noexcept {
      return static_cast<std::size_t>(pair * 0x9E3779B97F4A7C15ULL >> 20U);
    }
  };
  struct Merge {
    std::uint32_t rank;
    TokenId result;
  };
  std::vector<std::string> bytes_;
  std::unordered_map<std::string, TokenId, Hash, std::equal_to<>> tokens_;
  std::unordered_map<std::string, TokenId, Hash, std::equal_to<>> special_;
  std::unordered_map<std::uint64_t, Merge, Hash> merges_;
  std::array<TokenId, 256> byte_tokens_{};
};

}  // namespace gufo::models::muse_glimmer

#endif  // GUFO_MODELS_MUSE_GLIMMER_TOKENIZER_HPP_
