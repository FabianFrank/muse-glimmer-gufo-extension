#include "chat_template.hpp"

#include <map>
#include <stdexcept>

#include "check.hpp"
#include "fixture.hpp"

using namespace gufo::models::muse_glimmer;
namespace ext = gufo::ext;
namespace json = gufo::json;

namespace {

ext::ChatMessage Message(const json::Value& value) {
  static const std::map<std::string, ext::ChatRole> kRoles{
      {"system", ext::ChatRole::kSystem},
      {"developer", ext::ChatRole::kDeveloper},
      {"user", ext::ChatRole::kUser},
      {"assistant", ext::ChatRole::kAssistant},
      {"tool", ext::ChatRole::kTool}};
  std::string content;
  std::vector<ext::ChatMessage::ImagePart> images;
  if (const auto* parts = value.find("content"); parts->is_array()) {
    for (const auto& part : parts->items()) {
      if (part.member_str("type") == "image")
        images.push_back({.offset = content.size(), .bytes = nullptr});
      else
        content += part.member_str("text");
    }
  } else {
    content = parts->str();
  }
  ext::ChatMessage out(kRoles.at(value.member_str("role")), content,
                       value.member_str("name"),
                       value.member_str("reasoning_content"));
  out.images = std::move(images);
  out.tool_call_id = value.member_str("tool_call_id");
  if (const auto* calls = value.find("tool_calls")) {
    for (const auto& item : calls->items()) {
      const auto& function = *item.find("function");
      ext::ChatMessage::ToolCall call{.id = item.member_str("id"),
                                      .name = function.member_str("name")};
      for (const auto& [name, argument] :
           function.find("arguments")->members()) {
        call.arguments.push_back(
            {name,
             argument.is_string()
                 ? argument.str()
                 : argument.dump(json::Value::Numbers::kAsParsed),
             argument.is_string()});
      }
      out.tool_calls.push_back(std::move(call));
    }
  }
  return out;
}

void TestFixtures() {
  const std::map<std::string, gufo::ReasoningEffort> efforts{
      {"low", gufo::ReasoningEffort::kLow},
      {"medium", gufo::ReasoningEffort::kMedium},
      {"high", gufo::ReasoningEffort::kHigh}};
  const auto fixture = test::LoadFixture("chat_template.json");
  CHECK(fixture.find("cases")->size() > 10);
  for (const auto& value : fixture.find("cases")->items()) {
    std::vector<ext::ChatMessage> messages;
    for (const auto& message : value.find("messages")->items())
      messages.push_back(Message(message));
    std::vector<ext::ChatTool> tools;
    if (const auto* list = value.find("tools")) {
      for (const auto& tool : list->items()) {
        const auto& function = *tool.find("function");
        tools.push_back(
            {.name = function.member_str("name"),
             .description = function.member_str("description"),
             .parameters_json = function.find("parameters")
                                    ->dump(json::Value::Numbers::kAsParsed)});
      }
    }
    gufo::ReasoningOptions reasoning;
    if (const auto effort = value.member_str("reasoning_effort");
        !effort.empty())
      reasoning.effort = efforts.at(effort);
    auto options = ResolveChatOptions(reasoning, !tools.empty());
    options.current_date = value.member_str("current_date");
    const auto got = RenderChat(messages, tools, options);
    const auto want = value.member_str("text");
    if (got.text != want) {
      std::size_t at = 0;
      while (at < want.size() && at < got.text.size() &&
             got.text[at] == want[at])
        ++at;
      std::fprintf(stderr, "case %s differs at %zu:\n got: %s\nwant: %s\n",
                   value.member_str("name").c_str(), at,
                   got.text.substr(at, 160).c_str(),
                   want.substr(at, 160).c_str());
      CHECK(false);
    }
    CHECK(got.text.substr(got.messages_end) == "<|start|>assistant");
    CHECK(got.text.substr(0, got.system_end).ends_with("\"user\".<|eot|>"));
  }
}

void TestOptions() {
  const std::vector<ext::ChatMessage> messages{{ext::ChatRole::kUser, "x"}};
  gufo::ReasoningOptions off;
  off.enabled = false;
  CHECK(RenderChat(messages, {}, ResolveChatOptions(off, false))
            .text.ends_with("<|eot|><|start|>assistant to=user<|message|>"));
  CHECK(!ResolveChatOptions(off, true).answer_directly);
  CHECK(ResolveChatOptions(off, true).reasoning_strength == 8);
  CHECK(ResolveChatOptions({}, false).reasoning_strength == 512);
  bool threw = false;
  try {
    (void)RenderChat(std::vector<ext::ChatMessage>{{ext::ChatRole::kTool, "x"}},
                     {}, {});
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
}

}  // namespace

int main() {
  TestFixtures();
  TestOptions();
  return 0;
}
