// The GGUF path of the host: probe, configuration, weights and the CPU
// reference, on a random model. With MUSE_GLIMMER_GGUF set (and
// MUSE_GLIMMER_MODEL for the INT4 directory), also a released file.
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <gufo/ext/gguf_reader.hpp>
#include <vector>

#include "check.hpp"
#include "config.hpp"
#include "probe.hpp"
#include "reference.hpp"
#include "tiny_gguf.hpp"
#include "tokenizer.hpp"
#include "weights.hpp"

using namespace gufo::models::muse_glimmer;
using gufo::core::GgmlType;

namespace {

constexpr std::array kTypes{
    GgmlType::kQ4_K, GgmlType::kQ6_K, GgmlType::kIQ4_XS, GgmlType::kQ5_K,
    GgmlType::kQ8_0, GgmlType::kQ4_0, GgmlType::kIQ4_NL, GgmlType::kIQ3_S,
    GgmlType::kF16,  GgmlType::kBF16, GgmlType::kF32};

void TestTiny() {
  const test::TinyGguf files(kTypes);
  CHECK(ProbeMuseGlimmer(files.file.string()));
  std::string error;
  const auto model = ModelWeights::Open(files.file, &error);
  if (!model)
    std::fprintf(stderr, "%s\n", error.c_str());
  CHECK(model && model->IsGguf());
  const Config& c = model->config;
  CHECK(c.num_layers == 4 && c.QDim() == 4096 && c.KvDim() == 256);
  CHECK(c.sliding_window == 3 && c.IsSliding(2) && !c.IsSliding(3));
  CHECK(c.rope_theta[0] == 500000.0F && c.rope_theta[3] == 0.0F);
  CHECK(c.qk_scale == 1.0F && c.interleaved_rope && !c.qat_rounding);
  CHECK(c.output_multiplier == 0.2F && c.final_logit_softcap == 20.0F);
  // The files' gains already hold the implicit 1 and the query scale.
  CHECK(model->layers[0].attn_norm[0] >= 1.5F);
  CHECK(model->layers[0].q_norm[0] >= 3.87F &&
        model->layers[0].k_norm[0] >= 1.0F);
  CHECK(model->layers[0].ggml.q.rows == 4096 &&
        model->layers[0].ggml.o.cols == 4096);

  // No row sees later tokens, and the window is long enough to matter.
  const std::vector<std::int32_t> tokens{1, 5, 3, 3, 9, 15, 0, 2};
  const ReferenceOptions options{};  // the rounding does not apply
  const auto all = ReferenceLogits(*model, tokens, options);
  const auto prefix =
      ReferenceLogits(*model, std::span(tokens).first(5), options);
  CHECK(all.size() == tokens.size() * 16);
  for (std::size_t i = 0; i < prefix.size(); ++i) {
    CHECK(std::isfinite(all[i]) && std::fabs(all[i]) <= 20.0F);
    CHECK(std::fabs(all[i] - prefix[i]) < 1e-5F);
  }
  // Another model gives other logits.
  const test::TinyGguf other(kTypes, 99);
  const auto again = ModelWeights::Open(other.file, &error);
  CHECK(again);
  const auto different = ReferenceLogits(*again, tokens, options);
  double distance = 0.0;
  for (std::size_t i = 0; i < all.size(); ++i)
    distance += std::fabs(all[i] - different[i]);
  CHECK(distance > 1.0);
}

void TestRejects() {
  std::string error;
  // Q2_K is a GGML type the kernels do not read.
  const std::array unsupported{GgmlType::kQ2_K};
  const test::TinyGguf files(unsupported);
  CHECK(!ModelWeights::Open(files.file, &error));
  CHECK(error.find("not supported") != std::string::npos);
  CHECK(!ProbeMuseGlimmer((files.path / "nothing.gguf").string()));
  CHECK(!ProbeMuseGlimmer(files.path.string()));
}

void TestReleased() {
  const char* file = std::getenv("MUSE_GLIMMER_GGUF");
  if (file == nullptr)
    return;
  CHECK(ProbeMuseGlimmer(file));
  std::string error;
  const auto model = ModelWeights::Open(file, &error);
  if (!model)
    std::fprintf(stderr, "%s\n", error.c_str());
  CHECK(model && model->config.num_layers == 52);
  CHECK(model->config.hidden_size == 6656 &&
        model->config.vocab_size == 202048);
  CHECK(model->config.sliding_window == 2048);
  CHECK(model->layers[3].q_norm.size() == 128);

  const auto reader = gufo::core::GgufReader::OpenFile(file, &error);
  CHECK(reader);
  const auto gguf_tokenizer = Tokenizer::FromGguf(*reader, &error);
  if (!gguf_tokenizer)
    std::fprintf(stderr, "%s\n", error.c_str());
  CHECK(gguf_tokenizer && gguf_tokenizer->size() == 202048);
  const char* directory = std::getenv("MUSE_GLIMMER_MODEL");
  if (directory == nullptr)
    return;
  const auto json_tokenizer = Tokenizer::FromDirectory(directory, &error);
  CHECK(json_tokenizer && json_tokenizer->size() == gguf_tokenizer->size());
  for (TokenId id = 0; id < gguf_tokenizer->size(); ++id)
    CHECK(gguf_tokenizer->Bytes(id) == json_tokenizer->Bytes(id));
  for (const char* text :
       {"Hello, world!", "  indented\n\n\tcode(x) { return 3.14159; }",
        "<|start|>user<|message|>Bonjour le monde<|eom|>",
        "日本語のテキスト and emoji 🙂🙂", "1234567890 12345 1 22 333 4444"}) {
    CHECK(gguf_tokenizer->Encode(text) == json_tokenizer->Encode(text));
    CHECK(gguf_tokenizer->Encode(text, false) ==
          json_tokenizer->Encode(text, false));
  }
  CHECK(gguf_tokenizer->FindSpecial("<|eot|>") == 200008U);
}

}  // namespace

int main() {
  TestTiny();
  TestRejects();
  TestReleased();
  return 0;
}
