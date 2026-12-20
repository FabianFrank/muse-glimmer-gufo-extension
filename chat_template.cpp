#include "chat_template.hpp"

#include <algorithm>
#include <gufo/ext/json.hpp>
#include <stdexcept>
#include <utility>

namespace gufo::models::muse_glimmer {
namespace {

constexpr auto kAsParsed = json::Value::Numbers::kAsParsed;

void ReplaceAll(std::string& text, std::string_view from, std::string_view to) {
  for (std::size_t at = text.find(from); at != std::string::npos;
       at = text.find(from, at + to.size()))
    text.replace(at, from.size(), to);
}

// The template's esc, esc_header and esc_attr macros.
std::string Escape(std::string text) {
  ReplaceAll(text, "<|", "< |");
  ReplaceAll(text, "<image>", "< image>");
  ReplaceAll(text, "<video>", "< video>");
  return text;
}
std::string EscapeHeader(std::string text) {
  text = Escape(std::move(text));
  std::ranges::replace(text, '\r', ' ');
  std::ranges::replace(text, '\n', ' ');
  return text;
}
std::string EscapeAttribute(std::string text) {
  text = EscapeHeader(std::move(text));
  ReplaceAll(text, "&", "&amp;");
  ReplaceAll(text, "\"", "&quot;");
  ReplaceAll(text, "'", "&#39;");
  ReplaceAll(text, "<", "&lt;");
  ReplaceAll(text, ">", "&gt;");
  return text;
}
std::string EscapeJson(const std::string& text) {
  return Escape(json::Value(text).tojson());
}

std::string Content(const ext::ChatMessage& message) {
  const std::string text = message.content + message.framing_suffix;
  std::string out;
  std::size_t at = 0;
  for (const auto& image : message.images) {
    if (image.offset < at || image.offset > message.content.size())
      throw std::invalid_argument("image offsets are out of order");
    out += Escape(text.substr(at, image.offset - at));
    out += kImagePlaceholder;
    at = image.offset;
  }
  return out + Escape(text.substr(at));
}

bool IsInstruction(const ext::ChatMessage& message) {
  return message.role == ext::ChatRole::kSystem ||
         message.role == ext::ChatRole::kDeveloper;
}

std::string FunctionLine(const ext::ChatTool& tool) {
  json::Value parameters =
      json::parse(tool.parameters_json.empty() ? "{}" : tool.parameters_json);
  std::string schema;
  if (parameters.is_null() || parameters.empty()) {
    schema =
        R"({"type": "object", "properties": {}, "additionalProperties": false})";
  } else {
    schema = parameters.tojson(kAsParsed);
    if (parameters.is_object() &&
        !parameters.contains("additionalProperties")) {
      schema.pop_back();
      schema += ", \"additionalProperties\": false}";
    }
  }
  return "\n{\"name\": " + EscapeJson(tool.name) +
         ", \"description\": " + EscapeJson(tool.description) +
         ", \"parameters\": " + Escape(std::move(schema)) + "}";
}

std::string ToolDefinitions(std::span<const ext::ChatTool> tools) {
  std::string functions;
  for (const auto& tool : tools)
    functions += FunctionLine(tool);
  return R"(In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata
{"name": "", "description": ""}
// Function schemas)" +
         functions + R"(

Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.)";
}

std::string Recipients(std::span<const ext::ChatTool> tools) {
  std::string out = R"(Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
)";
  if (!tools.empty())
    out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
  out +=
      R"(- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "self", "commentary", )";
  if (!tools.empty())
    out += "\"" +
           EscapeHeader("[func_name] (e.g., " + tools.front().name + ")") +
           "\", ";
  return out + "\"user\".";
}

std::string SystemMessage(std::string instructions,
                          std::span<const ext::ChatTool> tools,
                          const ChatOptions& options) {
  // The template keeps instructions from imitating its reasoning line.
  ReplaceAll(instructions, "Reasoning effort", "Reasoning strength");
  ReplaceAll(instructions, "Reasoning Effort", "Reasoning Strength");
  ReplaceAll(instructions, "reasoning effort", "reasoning strength");
  ReplaceAll(instructions, "REASONING EFFORT", "REASONING STRENGTH");
  std::string out =
      "You are an open source large language model trained by Meta "
      "Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.";
  if (!options.current_date.empty())
    out += "\n\nCurrent date: " + options.current_date + ".";
  if (!instructions.empty())
    out += "\n\n" + instructions;
  if (!tools.empty())
    out += "\n\n" + ToolDefinitions(tools);
  if (!options.response_schema.empty())
    out +=
        "\n\nIn your final response to the user's latest message the "
        "output must adhere to the following json schema: " +
        Escape(options.response_schema);
  std::string lower = instructions;
  std::ranges::transform(lower, lower.begin(), [](unsigned char c) {
    return static_cast<char>(c >= 'A' && c <= 'Z' ? c + 32 : c);
  });
  if (lower.find("reasoning strength:") == std::string::npos)
    out += "\n\nReasoning strength: " +
           std::to_string(options.reasoning_strength) + ".";
  return out + "\n\n" + Recipients(tools);
}

std::string ToolCall(const ext::ChatMessage::ToolCall& call) {
  std::string out = "<atem:function_calls>\n<atem:invoke name=\"" +
                    EscapeAttribute(call.name) + "\">\n";
  for (const auto& argument : call.arguments) {
    std::string value = argument.value;
    if (!argument.is_string) {
      const json::Value parsed = json::parse(value);
      value = parsed.is_string() ? parsed.str() : parsed.tojson(kAsParsed);
    }
    out += "<atem:parameter name=\"" + EscapeAttribute(argument.name) + "\">" +
           Escape(std::move(value)) + "</atem:parameter>\n";
  }
  return out + "</atem:invoke>\n</atem:function_calls>";
}

std::string ToolName(std::span<const ext::ChatMessage> messages,
                     const ext::ChatMessage& result) {
  if (!result.name.empty())
    return result.name;
  std::string name = result.tool_call_id;
  for (const auto& message : messages) {
    for (const auto& call : message.tool_calls) {
      if (!call.id.empty() && call.id == result.tool_call_id)
        name = call.name;
    }
  }
  if (name.empty())
    throw std::invalid_argument(
        "tool message has no name and no matching tool_call_id");
  return name;
}

}  // namespace

std::string ResponseSchema(std::string_view response_format_json,
                           bool responses) {
  if (response_format_json.empty())
    return {};
  const json::Value format = json::parse(response_format_json);
  if (format.member_str("type") != "json_schema")
    return {};
  // Chat Completions nests the schema in "json_schema"; the Responses API's
  // text.format does not.
  const json::Value* specification =
      responses ? &format : format.find("json_schema");
  const json::Value* schema =
      specification ? specification->find("schema") : nullptr;
  return schema && schema->is_object() ? schema->tojson(kAsParsed) : "";
}

ChatOptions ResolveChatOptions(const ReasoningOptions& reasoning,
                               bool has_tools) {
  ChatOptions out;
  if (reasoning.enabled == false) {
    out.reasoning_strength = 8;
    out.answer_directly = !has_tools;
    return out;
  }
  switch (reasoning.effort.value_or(ReasoningEffort::kXHigh)) {
    case ReasoningEffort::kMinimal:
    case ReasoningEffort::kLow:
      out.reasoning_strength = 8;
      break;
    case ReasoningEffort::kMedium:
      out.reasoning_strength = 32;
      break;
    case ReasoningEffort::kHigh:
      out.reasoning_strength = 256;
      break;
    case ReasoningEffort::kXHigh:
    case ReasoningEffort::kMax:
      break;
  }
  return out;
}

RenderedPrompt RenderChat(std::span<const ext::ChatMessage> messages,
                          std::span<const ext::ChatTool> tools,
                          const ChatOptions& options) {
  const auto all = messages;
  std::string instructions;
  if (!messages.empty() && IsInstruction(messages.front())) {
    ext::ChatMessage first = messages.front();
    // Gufo's own instruction with the schema, which the template's line
    // replaces.
    if (!options.response_schema.empty())
      first.framing_suffix.clear();
    instructions = Content(first);
    messages = messages.subspan(1);
  }
  RenderedPrompt out;
  std::string& text = out.text;
  text = "<|begin_of_text|><|start|>system<|message|>" +
         SystemMessage(std::move(instructions), tools, options) + "<|eot|>";
  out.system_end = text.size();
  for (std::size_t i = 0; i < messages.size(); ++i) {
    const auto& message = messages[i];
    switch (message.role) {
      case ext::ChatRole::kSystem:
      case ext::ChatRole::kDeveloper:
        text += message.role == ext::ChatRole::kSystem ? "<|start|>system"
                                                       : "<|start|>developer";
        text += "<|message|>" + Content(message) + "<|eot|>";
        break;
      case ext::ChatRole::kUser:
        text += "<|start|>user<|message|>" + Content(message) + "<|eot|>";
        break;
      case ext::ChatRole::kTool: {
        const std::string name = ToolName(all, message);
        text += "<|start|>tool " + EscapeHeader(name) +
                "<|message|><tool_output name=\"" + EscapeAttribute(name) +
                "\">\n" + Content(message) + "\n</tool_output><|eot|>";
        break;
      }
      case ext::ChatRole::kAssistant: {
        if (!message.thought.empty())
          text += "<|start|>assistant to=self<|message|>" +
                  Escape(message.thought) + "<|eom|>";
        const std::string body = Content(message);
        if (message.tool_calls.empty()) {
          if (!body.empty() || message.thought.empty())
            text += "<|start|>assistant to=user<|message|>" + body + "<|eot|>";
          break;
        }
        if (!body.empty())
          text +=
              "<|start|>assistant to=commentary<|message|>" + body + "<|eom|>";
        const bool continues =
            i + 1 < messages.size() && messages[i + 1].role == message.role;
        for (std::size_t c = 0; c < message.tool_calls.size(); ++c) {
          const auto& call = message.tool_calls[c];
          const bool last = c + 1 == message.tool_calls.size();
          text += "<|start|>assistant to=" + EscapeHeader(call.name) +
                  "<|message|>" + ToolCall(call) +
                  (last && !continues ? "<|eot|>" : "<|eom|>");
        }
        break;
      }
    }
  }
  out.messages_end = text.size();
  text += "<|start|>assistant";
  if (options.answer_directly)
    text += " to=user<|message|>";
  return out;
}

}  // namespace gufo::models::muse_glimmer
