// From Gufo src/models/inkling2/text at 59699ad02, originally
// headbouyJB/inkling2-gufo (MIT, LICENSES/inkling2-gufo.txt). Muse Glimmer uses
// the same split pattern.
//
// Hand-written scanner equivalent to the split regex (tokenizer.json
// pre_tokenizer, behavior Isolated). std::regex is not used.
//
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
// |
// [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
// | \p{N}{1,3}
// | ?[^\s\p{L}\p{N}]+[\r\n/]*
// | \s*[\r\n]+
// | \s+(?!\S)
// | \s+
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::models::muse_glimmer {

/// Appends the [begin, end) byte ranges of the pieces of `text`, in order. The
/// ranges tile `text` exactly.
void SplitPieces(std::string_view text,
                 std::vector<std::pair<std::uint32_t, std::uint32_t>>* out);

}  // namespace gufo::models::muse_glimmer
