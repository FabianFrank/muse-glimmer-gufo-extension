#ifndef GUFO_MODELS_MUSE_GLIMMER_CHAT_TEMPLATE_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_CHAT_TEMPLATE_HPP_

#include <cstddef>
#include <gufo/ext/reasoning.hpp>
#include <gufo/ext/text.hpp>
#include <span>
#include <string>
#include <string_view>

namespace gufo::models::muse_glimmer {

/// What the template writes for an image.
inline constexpr std::string_view kImagePlaceholder = "<|patch|>";

struct ChatOptions {
  /// The template's "Reasoning strength": 8, 32, 256 or 512.
  int reasoning_strength{512};
  /// Ends the prompt inside a message to the user, so the model cannot reason
  /// first. The template has no such option; it renders past answers so.
  bool answer_directly{false};
  std::string current_date;  ///< "YYYY-MM-DD"; empty leaves the line out.
  /// The JSON schema the answer must follow, as ResponseSchema() returns it;
  /// empty leaves the line out. The line replaces the instruction that Gufo
  /// puts in the first message's framing_suffix, so the prompt has the schema
  /// once.
  std::string response_schema;
};

/// The schema of a response_format of type json_schema, as the template's
/// tojson writes it, or empty for any other request. `response_format_json` and
/// `responses` are ChatRequest's fields of the same names.
[[nodiscard]] std::string ResponseSchema(std::string_view response_format_json,
                                         bool responses);

/// Reasoning defaults to the template's highest level. With reasoning off the
/// model answers directly, except with tools: it must choose the recipient of
/// its message then, so it reasons at the lowest level.
[[nodiscard]] ChatOptions ResolveChatOptions(const ReasoningOptions& reasoning,
                                             bool has_tools);

struct RenderedPrompt {
  std::string text;
  /// End of the system message: what conversations with the same instructions,
  /// tools and response schema share.
  std::size_t system_end{0};
  /// End of the last message; the rest opens the reply.
  std::size_t messages_end{0};
};

/// Renders as the checkpoint's chat_template.jinja (SHA-256 in
/// tests/fixtures/chat_template.json). Request text cannot spell special
/// tokens: like the template, this breaks every "<|" in it. So the text holds
/// kImagePlaceholder once per image, in the order of the messages and of the
/// images in them. Throws std::invalid_argument where the template raises.
[[nodiscard]] RenderedPrompt RenderChat(
    std::span<const ext::ChatMessage> messages,
    std::span<const ext::ChatTool> tools, const ChatOptions& options);

}  // namespace gufo::models::muse_glimmer

#endif  // GUFO_MODELS_MUSE_GLIMMER_CHAT_TEMPLATE_HPP_
