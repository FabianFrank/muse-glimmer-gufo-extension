#include "weights.hpp"

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "check.hpp"
#include "probe.hpp"
#include "reference.hpp"
#include "tiny_model.hpp"

using namespace gufo::models::muse_glimmer;

namespace {

void TestDecode() {
  // Two groups: scale 0.5 and offset -7.5, then scale 2 and offset 1.
  std::array<std::uint8_t, 256> codes{};
  codes[0] = 0x2F;  // column 0 is 15, column 1 is 2
  codes[128] = 0x30;
  const std::array<std::uint8_t, 4> scale{0x00, 0x38, 0x00, 0x40};
  const std::array<std::uint8_t, 4> offset{0x80, 0xC7, 0x00, 0x3C};
  std::array<float, 512> row{};
  DecodeRow({.rows = 1,
             .cols = 512,
             .codes = codes.data(),
             .scale = scale.data(),
             .offset = offset.data()},
            0, row.data());
  CHECK(row[0] == 3.75F && row[1] == -2.75F && row[2] == -3.75F);
  CHECK(row[256] == 2.0F && row[257] == 8.0F && row[511] == 2.0F);
}

void TestActivations() {
  std::array<float, 4> row{127.0F, -127.0F, 2.5F, 3.4F};
  QuantizeActivations(row);  // scale 1; ties round to even
  CHECK(row[0] == 127.0F && row[1] == -127.0F);
  CHECK(row[2] == 2.0F && row[3] == 3.0F);
  std::array<float, 2> zero{};
  QuantizeActivations(zero);
  CHECK(zero[0] == 0.0F);

  std::array<float, 32> kv{};
  for (std::size_t i = 0; i < kv.size(); ++i)
    kv[i] = static_cast<float>(i % 16) - 4.0F;
  const auto exact = kv;
  QuantizeKv(kv);  // 16 levels one apart are representable
  CHECK(kv == exact);
}

void TestModel() {
  const test::TinyModel files;
  CHECK(ProbeMuseGlimmer(files.path.string()));
  std::string error;
  const auto model = ModelWeights::Open(files.path, &error);
  CHECK(model);
  CHECK(model->layers.size() == 4 && model->layers[0].o.cols == 4096);
  // Stored gains are in [0.5, 0.75); only the layer norms add 1.
  CHECK(model->layers[0].attn_norm[0] >= 1.5F);
  CHECK(model->output_norm[0] >= 0.5F && model->output_norm[0] < 0.75F);

  // No row sees later tokens, and the window is long enough to matter.
  const std::vector<std::int32_t> tokens{1, 5, 3, 3, 9, 15, 0, 2};
  for (const bool quantized : {false, true}) {
    const ReferenceOptions options{quantized, quantized};
    const auto all = ReferenceLogits(*model, tokens, options);
    const auto prefix =
        ReferenceLogits(*model, std::span(tokens).first(5), options);
    CHECK(all.size() == tokens.size() * 16);
    for (std::size_t i = 0; i < prefix.size(); ++i) {
      CHECK(std::isfinite(all[i]) && std::fabs(all[i]) <= 20.0F);
      CHECK(std::fabs(all[i] - prefix[i]) < 1e-5F);
    }
  }
}

void TestRejects() {
  std::string error;
  const test::TinyModel partial(
      "model.language_model.layers.2.mlp.up_proj.weight_offset");
  CHECK(!ModelWeights::Open(partial.path, &error));
  CHECK(error.find("layers.2.mlp.up_proj.weight_offset") != std::string::npos);

  const test::TinyModel files;
  const auto shard = files.path / "model.safetensors";
  std::filesystem::resize_file(shard, std::filesystem::file_size(shard) - 1);
  CHECK(!ModelWeights::Open(files.path, &error));

  std::ofstream(files.path / "model.safetensors.index.json")
      << R"({"weight_map":{"lm_head.weight_packed":"../model.safetensors"}})";
  CHECK(!ModelWeights::Open(files.path, &error));
  CHECK(error.find("invalid shard name") != std::string::npos);
  CHECK(!ProbeMuseGlimmer((files.path / "model.safetensors").string()));
  CHECK(!ProbeMuseGlimmer("/nonexistent"));
}

}  // namespace

int main() {
  TestDecode();
  TestActivations();
  TestModel();
  TestRejects();
  return 0;
}
