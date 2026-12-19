#include "vision/prompt.hpp"

#include <gufo/ext/sha256.hpp>
#include <stdexcept>
#include <utility>

#include "vision/resize.hpp"

namespace gufo::models::muse_glimmer::vision {
namespace {

void HashNumber(crypto::Sha256Hasher& hash, std::uint64_t value) {
  std::array<std::uint8_t, 8> bytes{};
  for (std::size_t i = 0; i < bytes.size(); ++i)
    bytes[i] = static_cast<std::uint8_t>(value >> (8 * i));
  hash.Update(bytes);
}

}  // namespace

std::shared_ptr<const PreparedImage> PrepareImage(
    std::span<const std::uint8_t> file, const VisionConfig& config) {
  const core::Image image = core::DecodeImage(file);
  const std::uint32_t side = config.patch_size * config.merge_size;
  const TokenGrid grid =
      GridFor(image.width, image.height, side, kMaxImageTokens);
  auto out = std::make_shared<PreparedImage>();
  out->pixels = ResizeLanczos(image, grid.width * side, grid.height * side);
  out->tokens = grid.width * grid.height;
  crypto::Sha256Hasher hash;
  HashNumber(hash, out->pixels.width);
  HashNumber(hash, out->pixels.height);
  hash.Update(out->pixels.pixels);
  out->digest = hash.Finish();
  return out;
}

ImageIdentity Identify(std::span<const PlacedImage> images) {
  ImageIdentity out;
  crypto::Sha256Hasher hash;
  for (const PlacedImage& placed : images) {
    out.prefixes.push_back({placed.first, out.all});
    HashNumber(hash, placed.first);
    hash.Update(placed.image->digest);
    const auto digest = hash.Digest();
    out.all.assign(digest.begin(), digest.end());
  }
  return out;
}

std::optional<std::vector<PlacedImage>> Realign(
    std::span<const PlacedImage> images,
    std::span<const ext::TextRunnerToken> tokens, TokenId patch,
    std::size_t common, std::size_t seam, std::size_t aligned_seam) {
  std::vector<PlacedImage> out;
  std::size_t from = common;
  for (const PlacedImage& placed : images) {
    PlacedImage moved = placed;
    if (placed.first >= seam) {
      moved.first = placed.first - seam + aligned_seam;
    } else if (placed.end() > common) {
      if (placed.first < common || placed.end() > seam)
        return std::nullopt;
      const auto at = ext::FindPlaceholderRun(tokens.first(aligned_seam), from,
                                              patch, placed.image->tokens);
      if (!at)
        return std::nullopt;
      moved.first = *at;
      from = moved.end();
    }
    out.push_back(std::move(moved));
  }
  return out;
}

void Expand(std::span<const TokenId> tokens, const ImageTokens& special,
            std::span<const std::shared_ptr<const PreparedImage>>* images,
            std::vector<TokenId>* out, std::vector<PlacedImage>* placed) {
  for (const TokenId token : tokens) {
    if (token != special.patch) {
      out->push_back(token);
      continue;
    }
    if (images->empty())
      throw std::logic_error("muse_glimmer: more placeholders than images");
    const auto& image = images->front();
    out->push_back(special.start);
    placed->push_back({out->size(), image});
    out->insert(out->end(), image->tokens, special.patch);
    out->push_back(special.end);
    *images = images->subspan(1);
  }
}

}  // namespace gufo::models::muse_glimmer::vision
