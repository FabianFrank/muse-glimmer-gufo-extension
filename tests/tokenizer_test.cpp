// Needs the checkpoint's tokenizer.json: set MUSE_GLIMMER_MODEL to its
// directory. Skipped otherwise.
#include "tokenizer.hpp"

#include <cstdlib>
#include <sstream>

#include "check.hpp"
#include "fixture.hpp"

using namespace gufo::models::muse_glimmer;

int main() {
  std::string error;
  CHECK(!Tokenizer::Parse("{}", &error) && !error.empty());
  CHECK(!Tokenizer::FromDirectory("/nonexistent", &error));
  const char* directory = std::getenv("MUSE_GLIMMER_MODEL");
  if (directory == nullptr)
    return 77;
  const auto tokenizer = Tokenizer::FromDirectory(directory, &error);
  if (!tokenizer)
    std::fprintf(stderr, "%s\n", error.c_str());
  CHECK(tokenizer && tokenizer->size() == 202048);
  CHECK(tokenizer->FindSpecial("<|eot|>") == 200008U);
  CHECK(!tokenizer->FindSpecial("eot"));
  const auto fixture = test::LoadFixture("tokenizer.json");
  CHECK(fixture.find("cases")->size() > 20);
  for (const auto& value : fixture.find("cases")->items()) {
    const std::string text = value.member_str("text");
    std::istringstream list(value.member_str("ids"));
    const std::vector<TokenId> want{std::istream_iterator<TokenId>(list), {}};
    const auto got = tokenizer->Encode(text);
    if (got != want) {
      std::fprintf(stderr, "differs on: %s\n", text.substr(0, 200).c_str());
      CHECK(false);
    }
    CHECK(tokenizer->Decode(got) == text);
    CHECK(tokenizer->Decode(tokenizer->Encode(text, false)) == text);
  }
  // Text alone never gives a special token.
  for (const TokenId token : tokenizer->Encode("<|start|><|eot|>", false))
    CHECK(token < 200000);
  return 0;
}
