#include "hip/executor.hpp"

#include <algorithm>
#include <stdexcept>

#include "hip/packed_gemm.hpp"

namespace gufo::models::muse_glimmer::rocm {
namespace {

void Check(hipError_t status, const char* what) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string("muse_glimmer: ") + what + ": " +
                             hipGetErrorString(status));
}

constexpr std::uint32_t RoundUp(std::uint32_t value, std::uint32_t unit) {
  return (value + unit - 1) / unit * unit;
}

}  // namespace

KvCache::~KvCache() {
  if (allocation != nullptr)
    (void)hipFree(allocation);
}

Executor::Executor(const DeviceModel& model, std::uint32_t max_rows,
                   std::uint32_t max_logit_rows, std::uint32_t max_context)
    : model_(model),
      max_rows_(max_rows),
      max_logit_rows_(std::min(max_logit_rows, max_rows)),
      max_context_(max_context),
      // At most 256 partials of a row and KV head.
      segment_(std::max(256U, RoundUp(max_context / 256, kKeyTile))) {
  const Config& c = model.config;
  if (max_rows == 0 || max_logit_rows == 0 || max_context == 0)
    throw std::invalid_argument("muse_glimmer: empty executor");
  const std::size_t widest = std::max({c.hidden_size, c.ffn_size, c.QDim()});
  // The first pass measures, the second assigns.
  std::uint8_t* base = nullptr;
  std::size_t size = 0;
  const auto place = [&](auto*& pointer, std::size_t count) {
    using T = std::remove_reference_t<decltype(*pointer)>;
    if (base != nullptr)
      pointer = reinterpret_cast<T*>(base + size);
    size += (count * sizeof(T) + 255) / 256 * 256;
  };
  const auto layout = [&] {
    size = 0;
    const std::size_t rows = max_rows_;
    place(x_, rows * c.hidden_size);
    place(hidden_, rows * c.hidden_size);
    place(q_, rows * c.QDim());
    place(q_half_, rows * c.QDim());
    place(k_, rows * c.KvDim());
    place(v_, rows * c.KvDim());
    place(attn_gate_, rows * c.QDim());
    place(attn_, rows * c.QDim());
    place(gate_, rows * c.ffn_size);
    place(up_, rows * c.ffn_size);
    place(act_.codes, rows * widest / 4);
    place(act_.sums, rows * widest / kGroupSize);
    place(act_.scale, rows);
    place(logits_, std::size_t{max_logit_rows_} * c.vocab_size);
    place(partials_,
          AttentionPartialFloats(c.num_kv_heads, max_context_, segment_));
  };
  layout();
  Check(hipStreamCreate(&stream_), "stream");
  Check(hipMalloc(&scratch_, size), "scratch memory");
  base = static_cast<std::uint8_t*>(scratch_);
  layout();
  Check(hipHostMalloc(reinterpret_cast<void**>(&tokens_),
                      max_rows_ * sizeof(std::int32_t)),
        "host memory");
  Check(hipHostMalloc(reinterpret_cast<void**>(&argmax_),
                      max_logit_rows_ * sizeof(std::int32_t)),
        "host memory");
}

Executor::~Executor() {
  if (stream_ != nullptr) {
    (void)hipStreamSynchronize(stream_);
    (void)hipStreamDestroy(stream_);
  }
  (void)hipFree(scratch_);
  (void)hipHostFree(tokens_);
  (void)hipHostFree(argmax_);
}

std::unique_ptr<KvCache> Executor::CreateCache(std::uint32_t max_context,
                                               std::string* error) const {
  const Config& c = model_.config;
  if (max_context == 0 || max_context > max_context_)
    throw std::invalid_argument("muse_glimmer: cache context out of range");
  auto cache = std::make_unique<KvCache>();
  cache->max_context = max_context;
  const std::uint32_t all = RoundUp(max_context, kKeyTile) / kKeyTile;
  const std::uint32_t ring = std::min(
      all, RoundUp(c.sliding_window + 2 * max_rows_, kKeyTile) / kKeyTile);
  const std::size_t tile = std::size_t{c.KvDim()} * kKeyTile;
  std::size_t values = 0;
  for (std::uint32_t i = 0; i < c.num_layers; ++i)
    values += 2 * tile * (c.IsSliding(i) ? ring : all);
  cache->bytes = values * sizeof(std::uint16_t);
  if (hipMalloc(&cache->allocation, cache->bytes) != hipSuccess) {
    cache->allocation = nullptr;
    if (error != nullptr)
      *error = "muse_glimmer: no device memory for " +
               std::to_string(cache->bytes >> 20) + " MiB of context";
    return nullptr;
  }
  // Attention multiplies masked slots by zero, so they must be finite.
  Check(hipMemset(cache->allocation, 0, cache->bytes), "clearing a cache");
  auto* at = static_cast<std::uint16_t*>(cache->allocation);
  for (std::uint32_t i = 0; i < c.num_layers; ++i) {
    const std::uint32_t tiles = c.IsSliding(i) ? ring : all;
    cache->layers.push_back(
        {.k = at, .v = at + tile * tiles, .ring_tiles = tiles});
    at += 2 * tile * tiles;
  }
  return cache;
}

void Executor::Project(const DeviceMatrix& w, const DeviceActivations& x,
                       float* y, std::uint32_t rows) {
  const bool launched = rows <= kMaxGemvRows
                            ? LaunchPackedGemv(w, x, y, rows, stream_)
                            : LaunchPackedGemm(w, x, y, rows, stream_);
  if (!launched)
    throw std::logic_error("muse_glimmer: unsupported projection");
}

void Executor::Layer(KvCache& cache, std::uint32_t index, std::uint32_t rows,
                     std::uint32_t first_position) {
  const Config& c = model_.config;
  const DeviceLayer& w = model_.layers[index];
  const bool sliding = c.IsSliding(index);
  // act_ holds the normalized attention input.
  Project(w.q, act_, q_, rows);
  Project(w.k, act_, k_, rows);
  Project(w.v, act_, v_, rows);
  Project(w.attn_gate, act_, attn_gate_, rows);
  PrepareAttention({.q = q_,
                    .k = k_,
                    .v = v_,
                    .q_out = q_half_,
                    .cache = cache.layers[index],
                    .rows = rows,
                    .kv_heads = c.num_kv_heads,
                    .first_position = first_position,
                    .eps = c.rms_eps,
                    .qk_scale = c.qk_scale,
                    .turns = w.turns,
                    .int4_kv = !sliding},
                   stream_);
  Attention({.q = q_half_,
             .gate = attn_gate_,
             .cache = cache.layers[index],
             .out = attn_,
             .partials = partials_,
             .rows = rows,
             .kv_heads = c.num_kv_heads,
             .first_position = first_position,
             .window = sliding ? c.sliding_window : 0,
             .segment = segment_},
            stream_);
  QuantizeActivationRows(attn_, act_, rows, c.QDim(), stream_);
  Project(w.o, act_, hidden_, rows);
  AddNormArgs norm{.x = x_,
                   .add = hidden_,
                   .add_gain = w.post_attn_norm,
                   .add_eps = c.post_norm_eps,
                   .gain = w.ffn_norm,
                   .eps = c.rms_eps,
                   .out = act_,
                   .rows = rows,
                   .cols = c.hidden_size};
  AddNormQuantize(norm, stream_);
  Project(w.ffn_gate, act_, gate_, rows);
  Project(w.ffn_up, act_, up_, rows);
  SwiGluQuantize(gate_, up_, act_, rows, c.ffn_size, stream_);
  Project(w.ffn_down, act_, hidden_, rows);
  norm.add_gain = w.post_ffn_norm;
  norm.gain = index + 1 < c.num_layers ? model_.layers[index + 1].attn_norm
                                       : model_.output_norm;
  AddNormQuantize(norm, stream_);
}

void Executor::Forward(KvCache& cache, std::span<const std::int32_t> tokens,
                       std::uint32_t first_position, std::uint32_t logit_rows) {
  const Config& c = model_.config;
  const auto rows = static_cast<std::uint32_t>(tokens.size());
  if (tokens.empty() || tokens.size() > max_rows_ || logit_rows > rows ||
      logit_rows > max_logit_rows_ || first_position > cache.max_context ||
      rows > cache.max_context - first_position)
    throw std::invalid_argument("muse_glimmer: forward out of range");
  for (const std::int32_t token : tokens) {
    if (token < 0 || static_cast<std::uint32_t>(token) >= c.vocab_size)
      throw std::invalid_argument("muse_glimmer: token out of range");
  }
  // The previous forward may still be reading the token buffer.
  Check(hipStreamSynchronize(stream_), "forward");
  std::ranges::copy(tokens, tokens_);
  EmbedTokens(model_.embedding, tokens_, x_, rows, c.rms_eps, stream_);
  AddNormQuantize({.x = x_,
                   .add = nullptr,
                   .add_gain = nullptr,
                   .add_eps = 0.0F,
                   .gain = model_.layers[0].attn_norm,
                   .eps = c.rms_eps,
                   .out = act_,
                   .rows = rows,
                   .cols = c.hidden_size},
                  stream_);
  for (std::uint32_t i = 0; i < c.num_layers; ++i) {
    Layer(cache, i, rows, first_position);
    if (tap_)
      tap_(i, x_, rows, stream_);
  }
  last_logit_rows_ = logit_rows;
  if (logit_rows == 0)
    return;
  const std::size_t skip = rows - logit_rows;
  Project(model_.lm_head,
          {.codes = act_.codes + skip * (c.hidden_size / 4),
           .sums = act_.sums + skip * (c.hidden_size / kGroupSize),
           .scale = act_.scale + skip},
          logits_, logit_rows);
  CapLogits(logits_, std::size_t{logit_rows} * c.vocab_size,
            c.output_multiplier, c.final_logit_softcap, stream_);
}

void Executor::ReadLogits(std::vector<float>* out) {
  out->resize(std::size_t{last_logit_rows_} * model_.config.vocab_size);
  Check(hipStreamSynchronize(stream_), "forward");
  Check(hipMemcpy(out->data(), logits_, out->size() * sizeof(float),
                  hipMemcpyDeviceToHost),
        "reading logits");
}

std::vector<std::int32_t> Executor::ReadArgmax() {
  ArgmaxRows(logits_, argmax_, last_logit_rows_, model_.config.vocab_size,
             stream_);
  Check(hipStreamSynchronize(stream_), "forward");
  return {argmax_, argmax_ + last_logit_rows_};
}

}  // namespace gufo::models::muse_glimmer::rocm
