#include "tokenizer.hpp"

#include <algorithm>
#include <fstream>
#include <functional>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/json.hpp>
#include <iterator>
#include <queue>
#include <stdexcept>
#include <utility>
#include <variant>

#include "pretokenizer.hpp"

namespace gufo::models::muse_glimmer {
namespace {

constexpr TokenId kNone = 0xFFFFFFFFU;
constexpr std::string_view kOpen = "<|";
constexpr std::string_view kClose = "|>";
/// The pattern pretokenizer.cpp implements.
constexpr std::string_view kSplitPattern =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

/// GPT-2's printable spelling of bytes, as code point -> byte.
const std::unordered_map<std::uint32_t, char>& ByteSpelling() {
  static const auto map = [] {
    std::unordered_map<std::uint32_t, char> out;
    std::uint32_t next = 256;
    for (std::uint32_t b = 0; b < 256; ++b) {
      const bool direct = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) ||
                          (b >= 0xAE && b <= 0xFF);
      out.emplace(direct ? b : next++, static_cast<char>(b));
    }
    return out;
  }();
  return map;
}

std::string Unspell(std::string_view text) {
  std::string out;
  for (std::size_t i = 0; i < text.size();) {
    const auto lead = static_cast<unsigned char>(text[i]);
    std::uint32_t code = lead;
    std::size_t size = 1;
    if (lead >= 0xC0 && i + 1 < text.size()) {  // all code points are < 0x800
      code = (lead & 0x1FU) << 6U |
             (static_cast<unsigned char>(text[i + 1]) & 0x3FU);
      size = 2;
    }
    const auto found = ByteSpelling().find(code);
    if (lead >= 0xE0 || found == ByteSpelling().end())
      throw std::runtime_error("token is not in byte-level spelling");
    out += found->second;
    i += size;
  }
  return out;
}

const json::Value& Member(const json::Value& object, const char* key) {
  const json::Value* value = object.find(key);
  if (value == nullptr)
    throw std::runtime_error(std::string("missing ") + key);
  return *value;
}

void CheckPipeline(const json::Value& root) {
  if (!Member(root, "normalizer").is_null())
    throw std::runtime_error("unsupported normalizer");
  const auto& steps = Member(Member(root, "pre_tokenizer"), "pretokenizers");
  if (steps.size() != 2 || steps.items()[0].member_str("type") != "Split" ||
      Member(steps.items()[0], "pattern").member_str("Regex") !=
          kSplitPattern ||
      steps.items()[0].member_str("behavior") != "Isolated" ||
      steps.items()[1].member_str("type") != "ByteLevel" ||
      Member(steps.items()[1], "add_prefix_space").as_bool(true) ||
      Member(steps.items()[1], "use_regex").as_bool(true))
    throw std::runtime_error("unsupported pre-tokenizer");
  const auto& model = Member(root, "model");
  if (model.member_str("type") != "BPE" ||
      !Member(model, "ignore_merges").as_bool())
    throw std::runtime_error("unsupported model");
}

}  // namespace

std::unique_ptr<Tokenizer> Tokenizer::FromDirectory(
    const std::filesystem::path& directory, std::string* error) {
  std::ifstream file(directory / "tokenizer.json", std::ios::binary);
  if (!file) {
    if (error != nullptr)
      *error = "cannot read " + (directory / "tokenizer.json").string();
    return nullptr;
  }
  const std::string text{std::istreambuf_iterator<char>(file), {}};
  return Parse(text, error);
}

std::unique_ptr<Tokenizer> Tokenizer::Parse(std::string_view text,
                                            std::string* error) {
  try {
    const json::Value root = json::parse(text);
    CheckPipeline(root);
    const auto& model = Member(root, "model");
    const auto& vocabulary = Member(model, "vocab").members();
    const auto& added = Member(root, "added_tokens").items();
    std::unique_ptr<Tokenizer> out(new Tokenizer);
    const std::size_t total = vocabulary.size() + added.size();
    out->bytes_.resize(total);
    std::vector<bool> seen(total);
    const auto place = [&](const json::Value& id, std::string bytes) {
      const std::size_t at = id.as_size(total);
      if (at >= total || seen[at])
        throw std::runtime_error("token ids are not dense");
      seen[at] = true;
      out->bytes_[at] = std::move(bytes);
      return static_cast<TokenId>(at);
    };
    out->byte_tokens_.fill(kNone);
    out->tokens_.reserve(vocabulary.size());
    for (const auto& [spelling, id] : vocabulary) {
      const TokenId token = place(id, Unspell(spelling));
      const std::string& bytes = out->bytes_[token];
      if (bytes.empty())
        throw std::runtime_error("empty token");
      if (bytes.size() == 1)
        out->byte_tokens_[static_cast<unsigned char>(bytes[0])] = token;
      out->tokens_.emplace(bytes, token);
    }
    if (std::ranges::find(out->byte_tokens_, kNone) != out->byte_tokens_.end())
      throw std::runtime_error("a single-byte token is missing");
    for (const auto& token : added) {
      std::string spelling = token.member_str("content");
      // Encode finds special tokens by these delimiters.
      if (!spelling.starts_with(kOpen) || !spelling.ends_with(kClose) ||
          spelling.size() <= 4 ||
          spelling.find(kOpen, 1) != std::string::npos ||
          spelling.find(kClose) != spelling.size() - 2)
        throw std::runtime_error("unsupported added token " + spelling);
      const TokenId id = place(Member(token, "id"), spelling);
      out->special_.emplace(std::move(spelling), id);
    }
    const auto& merges = Member(model, "merges").items();
    out->merges_.reserve(merges.size());
    std::uint32_t rank = 0;
    for (const auto& merge : merges) {
      if (merge.size() != 2)
        throw std::runtime_error("malformed merge");
      const std::string left = Unspell(merge.items()[0].str());
      const std::string right = Unspell(merge.items()[1].str());
      const auto a = out->tokens_.find(left);
      const auto b = out->tokens_.find(right);
      const auto joined = out->tokens_.find(left + right);
      if (a == out->tokens_.end() || b == out->tokens_.end() ||
          joined == out->tokens_.end())
        throw std::runtime_error("a merge names an unknown token");
      out->merges_.emplace(std::uint64_t{a->second} << 32U | b->second,
                           Merge{rank++, joined->second});
    }
    return out;
  } catch (const std::exception& exception) {
    if (error != nullptr)
      *error = std::string("tokenizer.json: ") + exception.what();
    return nullptr;
  }
}

std::unique_ptr<Tokenizer> Tokenizer::FromGguf(const core::GgufReader& reader,
                                               std::string* error) {
  try {
    if (reader.GetMetadataString("tokenizer.ggml.model") != "gpt2" ||
        reader.GetMetadataString("tokenizer.ggml.pre") != "inkling2")
      throw std::runtime_error("unsupported tokenizer model or pre-tokenizer");
    const auto tokens = reader.GetMetadataStringArray("tokenizer.ggml.tokens");
    const auto merges = reader.GetMetadataStringArray("tokenizer.ggml.merges");
    std::vector<std::int64_t> types;
    if (const auto* meta = reader.FindMetadata("tokenizer.ggml.token_type")) {
      if (const auto* signeds =
              std::get_if<std::vector<std::int64_t>>(&meta->value)) {
        types = *signeds;
      } else if (const auto* unsigneds =
                     std::get_if<std::vector<std::uint64_t>>(&meta->value)) {
        types.assign(unsigneds->begin(), unsigneds->end());
      }
    }
    if (tokens.empty() || types.size() != tokens.size() || merges.empty())
      throw std::runtime_error("missing tokens, token types or merges");
    std::unique_ptr<Tokenizer> out(new Tokenizer);
    out->bytes_.resize(tokens.size());
    out->byte_tokens_.fill(kNone);
    out->tokens_.reserve(tokens.size());
    for (std::size_t id = 0; id < tokens.size(); ++id) {
      const auto token = static_cast<TokenId>(id);
      if (types[id] == 3) {  // control
        std::string spelling(tokens[id]);
        if (!spelling.starts_with(kOpen) || !spelling.ends_with(kClose) ||
            spelling.size() <= 4 ||
            spelling.find(kOpen, 1) != std::string::npos ||
            spelling.find(kClose) != spelling.size() - 2)
          throw std::runtime_error("unsupported control token " + spelling);
        out->bytes_[id] = spelling;
        out->special_.emplace(std::move(spelling), token);
      } else if (types[id] == 1) {  // normal
        out->bytes_[id] = Unspell(tokens[id]);
        const std::string& bytes = out->bytes_[id];
        if (bytes.empty())
          throw std::runtime_error("empty token");
        if (bytes.size() == 1)
          out->byte_tokens_[static_cast<unsigned char>(bytes[0])] = token;
        out->tokens_.emplace(bytes, token);
      } else {
        throw std::runtime_error("unsupported token type");
      }
    }
    if (std::ranges::find(out->byte_tokens_, kNone) != out->byte_tokens_.end())
      throw std::runtime_error("a single-byte token is missing");
    out->merges_.reserve(merges.size());
    std::uint32_t rank = 0;
    for (const std::string_view merge : merges) {
      const std::size_t space = merge.find(' ');
      if (space == std::string_view::npos || space == 0 ||
          space + 1 == merge.size() ||
          merge.find(' ', space + 1) != std::string_view::npos)
        throw std::runtime_error("malformed merge");
      const std::string left = Unspell(merge.substr(0, space));
      const std::string right = Unspell(merge.substr(space + 1));
      const auto a = out->tokens_.find(left);
      const auto b = out->tokens_.find(right);
      const auto joined = out->tokens_.find(left + right);
      if (a == out->tokens_.end() || b == out->tokens_.end() ||
          joined == out->tokens_.end())
        throw std::runtime_error("a merge names an unknown token");
      out->merges_.emplace(std::uint64_t{a->second} << 32U | b->second,
                           Merge{rank++, joined->second});
    }
    return out;
  } catch (const std::exception& exception) {
    if (error != nullptr)
      *error = std::string("gguf tokenizer: ") + exception.what();
    return nullptr;
  }
}

void Tokenizer::EncodePiece(std::string_view piece,
                            std::vector<TokenId>* out) const {
  // A piece that is a token is that token, whatever the merges say.
  if (const auto whole = tokens_.find(piece); whole != tokens_.end()) {
    out->push_back(whole->second);
    return;
  }
  struct Symbol {
    TokenId token;
    std::int32_t previous, next;
  };
  struct Candidate {
    std::uint32_t rank;
    std::int32_t left;
    TokenId left_token, right_token, result;
    bool operator>(const Candidate& other) const {
      return rank != other.rank ? rank > other.rank : left > other.left;
    }
  };
  const auto size = static_cast<std::int32_t>(piece.size());
  std::vector<Symbol> symbols(piece.size());
  for (std::int32_t i = 0; i < size; ++i)
    symbols[i] = {byte_tokens_[static_cast<unsigned char>(piece[i])], i - 1,
                  i + 1 < size ? i + 1 : -1};
  std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> queue;
  const auto propose = [&](std::int32_t left) {
    if (left < 0 || symbols[left].next < 0)
      return;
    const TokenId a = symbols[left].token;
    const TokenId b = symbols[symbols[left].next].token;
    if (const auto merge = merges_.find(std::uint64_t{a} << 32U | b);
        merge != merges_.end())
      queue.push({merge->second.rank, left, a, b, merge->second.result});
  };
  for (std::int32_t i = 0; i < size; ++i)
    propose(i);
  while (!queue.empty()) {
    const Candidate best = queue.top();
    queue.pop();
    Symbol& left = symbols[best.left];
    // A symbol merged into its left neighbor has the token kNone.
    if (left.token != best.left_token || left.next < 0 ||
        symbols[left.next].token != best.right_token)
      continue;
    Symbol& right = symbols[left.next];
    left.token = best.result;
    right.token = kNone;
    left.next = right.next;
    if (left.next >= 0)
      symbols[left.next].previous = best.left;
    propose(left.previous);
    propose(best.left);
  }
  for (std::int32_t i = 0; i >= 0; i = symbols[i].next)
    out->push_back(symbols[i].token);
}

void Tokenizer::EncodeText(std::string_view text,
                           std::vector<TokenId>* out) const {
  std::vector<std::pair<std::uint32_t, std::uint32_t>> pieces;
  SplitPieces(text, &pieces);
  for (const auto& [begin, end] : pieces)
    EncodePiece(text.substr(begin, end - begin), out);
}

std::vector<TokenId> Tokenizer::Encode(std::string_view text,
                                       bool parse_special) const {
  std::vector<TokenId> out;
  std::size_t done = 0;
  std::size_t at = parse_special ? text.find(kOpen) : std::string_view::npos;
  while (at != std::string_view::npos) {
    const std::size_t close = text.find(kClose, at + kOpen.size());
    if (close == std::string_view::npos)
      break;
    const std::size_t end = close + kClose.size();
    const auto found = special_.find(text.substr(at, end - at));
    if (found == special_.end()) {
      at = text.find(kOpen, at + 1);
      continue;
    }
    EncodeText(text.substr(done, at - done), &out);
    out.push_back(found->second);
    done = end;
    at = text.find(kOpen, done);
  }
  EncodeText(text.substr(done), &out);
  return out;
}

std::string_view Tokenizer::Bytes(TokenId token) const {
  return token < bytes_.size() ? std::string_view(bytes_[token])
                               : std::string_view();
}

std::string Tokenizer::Decode(std::span<const TokenId> tokens) const {
  std::string out;
  for (const TokenId token : tokens)
    out += Bytes(token);
  return out;
}

std::optional<TokenId> Tokenizer::FindSpecial(std::string_view spelling) const {
  const auto found = special_.find(spelling);
  if (found == special_.end())
    return std::nullopt;
  return found->second;
}

}  // namespace gufo::models::muse_glimmer
