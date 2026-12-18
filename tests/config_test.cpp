#include "config.hpp"

#include <string>

#include "check.hpp"
#include "tiny_model.hpp"

using gufo::models::muse_glimmer::Config;
using gufo::models::muse_glimmer::test::kTinyConfig;

namespace {

void Rejects(const std::string& from, const std::string& to) {
  std::string text = kTinyConfig;
  const auto at = text.find(from);
  CHECK(at != std::string::npos);
  text.replace(at, from.size(), to);
  std::string error;
  CHECK(!Config::Parse(text, &error));
  CHECK(error.starts_with("config.json: "));
}

}  // namespace

int main() {
  std::string error;
  const auto config = Config::Parse(kTinyConfig, &error);
  CHECK(config);
  CHECK(config->num_layers == 4 && config->QDim() == 4096);
  CHECK(config->KvDim() == 256 && config->sliding_window == 3);
  CHECK(config->IsSliding(0) && !config->IsSliding(3));
  CHECK(config->rope_theta[0] == 500000.0F && config->rope_theta[3] == 0.0F);
  CHECK(config->qk_scale == 3.87F);

  Rejects("\"muse_glimmer\"", "\"other\"");
  // The BF16 and NVFP4 repositories share the model type.
  Rejects("fractional_q4", "modelopt");
  Rejects("\"group_size\": 256", "\"group_size\": 32");
  Rejects("\"hidden_size\": 512", "\"hidden_size\": 250");
  Rejects("\"hidden_size\": 512", "\"hidden_size\": -512");
  Rejects("\"silu\"", "\"gelu\"");
  Rejects("\"attention_bias\": false", "\"attention_bias\": true");
  Rejects("\"num_hidden_layers\": 4", "\"num_hidden_layers\": 5");
  Rejects("\"full_attention\"", "\"linear_attention\"");
  Rejects("500000.0, 0]", "500000.0, 500000.0]");
  CHECK(!Config::Parse("not json", &error));
  CHECK(!Config::Parse("{}", nullptr));
  return 0;
}
