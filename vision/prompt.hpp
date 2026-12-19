#ifndef GUFO_MODELS_MUSE_GLIMMER_VISION_PROMPT_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_VISION_PROMPT_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/image.hpp>
#include <gufo/ext/text.hpp>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "tokenizer.hpp"
#include "vision/weights.hpp"

namespace gufo::models::muse_glimmer::vision {

/// Most tokens of one image, the released processor's `max_image_tokens`.
inline constexpr std::uint32_t kMaxImageTokens = 4096;

/// What the prompt holds for an image: `<|image_start|>`, one `<|patch|>` per
/// token and `<|image_end|>`.
struct ImageTokens {
  TokenId start{0};
  TokenId patch{0};
  TokenId end{0};
};

/// An image resized to whole tokens.
struct PreparedImage {
  core::Image pixels;
  std::uint32_t tokens{0};
  std::array<std::uint8_t, 32> digest{};  ///< Of the size and pixels.
};
/// Decodes and resizes an image file. Throws std::invalid_argument when it is
/// not one.
[[nodiscard]] std::shared_ptr<const PreparedImage> PrepareImage(
    std::span<const std::uint8_t> file, const VisionConfig& config);

/// An image's rows in a prompt. Like the text's they attend to what is before
/// them only, so a prefill may stop inside.
struct PlacedImage {
  std::size_t first{0};  ///< Position of its first `<|patch|>`.
  std::shared_ptr<const PreparedImage> image;
  [[nodiscard]] std::size_t end() const { return first + image->tokens; }
};

/// What the images add to the meaning of a prompt's tokens.
struct ImageIdentity {
  std::vector<std::uint8_t> all;  ///< Empty without images.
  /// Per image, its first row and the identity of those before it.
  std::vector<ext::ContinuationInputPrefix> prefixes;
};
[[nodiscard]] ImageIdentity Identify(std::span<const PlacedImage> images);

/// The images where another tokenization of the same text has them; see
/// ext::TextPromptContext::Realigned. Nothing when one cannot move.
[[nodiscard]] std::optional<std::vector<PlacedImage>> Realign(
    std::span<const PlacedImage> images,
    std::span<const ext::TextRunnerToken> tokens, TokenId patch,
    std::size_t common, std::size_t seam, std::size_t aligned_seam);

/// Appends `tokens` to `out`, with an image's tokens for each `<|patch|>`,
/// which a tokenized prompt holds once per image. The images come from the
/// front of `images`, which loses them, and go to `placed`.
void Expand(std::span<const TokenId> tokens, const ImageTokens& special,
            std::span<const std::shared_ptr<const PreparedImage>>* images,
            std::vector<TokenId>* out, std::vector<PlacedImage>* placed);

}  // namespace gufo::models::muse_glimmer::vision

#endif  // GUFO_MODELS_MUSE_GLIMMER_VISION_PROMPT_HPP_
