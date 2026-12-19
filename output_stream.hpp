#ifndef GUFO_MODELS_MUSE_GLIMMER_OUTPUT_STREAM_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_OUTPUT_STREAM_HPP_

#include <cstdint>
#include <gufo/ext/text.hpp>
#include <optional>
#include <string>
#include <string_view>

namespace gufo::models::muse_glimmer {

/// What the host reads as reasoning. Not "<think>", which an answer may
/// mention.
inline constexpr std::string_view kThoughtOpen = "<|think|>";
inline constexpr std::string_view kThoughtClose = "<|/think|>";

/// Turns the model's reply into the text the host parses.
///
/// The reply continues "<|start|>assistant" with addressed messages:
///   " to=self<|message|>" THOUGHT "<|eom|><|start|>assistant to=NAME
///   <|message|>" CALL "<|eom|><|start|>assistant to=user<|message|>" ANSWER
/// The headers are dropped. Thoughts come out between kThoughtOpen and
/// kThoughtClose, messages to the user or "commentary" as plain text, and
///   <atem:function_calls>\n<atem:invoke name="NAME">\n
///   <atem:parameter name="KEY">VALUE</atem:parameter>\n</atem:invoke>\n
///   </atem:function_calls>
/// in Qwen's syntax, whose parser types the untyped values by the tool's
/// schema. Anything malformed stays visible as text.
class OutputStream {
public:
  enum class Control : std::uint8_t { kNone, kStart, kMessage, kEnd };

  OutputStream() = default;
  /// `in_answer`: the prompt ended inside a message to the user.
  /// `tools`: calls may occur; otherwise their markup is text.
  OutputStream(bool in_answer, bool tools)
      : phase_(in_answer ? Phase::kBody : Phase::kHeader), tools_(tools) {}

  /// The text that becomes certain with the next token, given its bytes.
  [[nodiscard]] std::string Push(std::string_view bytes, Control control);
  /// The text still held back if generation ended here.
  [[nodiscard]] std::string Held() const;
  [[nodiscard]] bool InThought() const noexcept {
    return phase_ == Phase::kThought;
  }

private:
  enum class Phase : std::uint8_t {
    kHeader,  ///< after "<|start|>assistant", before "<|message|>"
    kThought,
    kBody,
    kCall,     ///< inside <atem:function_calls>, between its tags
    kValue,    ///< inside a parameter's value
    kBetween,  ///< after a message's end, before "<|start|>"
  };
  std::string OpenMessage();
  std::string Text(std::string_view bytes);

  Phase phase_{Phase::kHeader};
  bool tools_{false};
  /// The header follows a generated "<|start|>", so it begins with the role.
  bool role_{false};
  bool wrote_body_{false};
  /// A separator owed before the next body text.
  bool separate_{false};
  std::string held_;
};

// Grammars constrain the model's own spelling.

/// The call syntax a request's grammar uses.
[[nodiscard]] sampling::JsonConstraint::ToolSyntax CallGrammar(
    const ext::ChatRequest& request);
/// The thought's delimiters in the model's spelling.
[[nodiscard]] ext::ReasoningMarkup ThoughtGrammar(
    const ext::ChatRequest& request);

}  // namespace gufo::models::muse_glimmer

#endif  // GUFO_MODELS_MUSE_GLIMMER_OUTPUT_STREAM_HPP_
