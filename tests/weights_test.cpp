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

// Within 1e-6 of each other and far from zero, low / scale does not fit in
// binary16. The widened scale keeps the group within the offset's binary16
// precision of its inputs, instead of infinite.
void TestKvNearlyConstant() {
  for (const float base : {1.0F, -3.0F, 0.01F, 100.0F}) {
    std::array<float, 32> kv;
    kv.fill(base);
    kv[0] += 0x1p-22F;
    const auto exact = kv;
    QuantizeKv(kv);
    for (std::size_t i = 0; i < kv.size(); ++i) {
      CHECK(std::isfinite(kv[i]));
      CHECK(std::fabs(kv[i] - exact[i]) <= std::fabs(base) * 0x1p-10F);
    }
  }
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

/// Overwrites the first value of the binary16 tensor `name` in the model's one
/// shard.
void Poke(const test::TinyModel& files, const std::string& name,
          std::uint16_t value) {
  const auto shard = files.path / "model.safetensors";
  std::fstream file(shard, std::ios::binary | std::ios::in | std::ios::out);
  std::uint64_t size = 0;
  file.read(reinterpret_cast<char*>(&size), 8);
  std::string header(size, '\0');
  file.read(header.data(), std::streamsize(size));
  const auto entry = header.find("\"" + name + "\"");
  CHECK(entry != std::string::npos);
  const auto begin = std::stoull(
      header.substr(header.find('[', header.find("data_offsets", entry)) + 1));
  file.seekp(std::streamoff(8 + size + begin));
  file.write(reinterpret_cast<const char*>(&value), 2);
}

void TestNonFiniteParameters() {
  const std::string up = "model.language_model.layers.2.mlp.up_proj";
  for (const std::string suffix : {".weight_scale", ".weight_offset"}) {
    for (const std::uint16_t value : {0x7C00, 0xFC00, 0x7E00}) {  // inf, NaN
      const test::TinyModel files;
      Poke(files, up + suffix, value);
      std::string error;
      CHECK(!ModelWeights::Open(files.path, &error));
      CHECK(error.find(up + suffix) != std::string::npos);
      CHECK(error.find("non-finite") != std::string::npos);
    }
  }
  const test::TinyModel largest;  // 65504 is the largest finite value
  Poke(largest, up + ".weight_scale", 0x7BFF);
  std::string error;
  CHECK(ModelWeights::Open(largest.path, &error));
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
  TestKvNearlyConstant();
  TestModel();
  TestNonFiniteParameters();
  TestRejects();
  return 0;
}
