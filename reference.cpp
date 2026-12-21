#include "reference.hpp"

#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace gufo::models::muse_glimmer {
namespace {

constexpr float kMinScale = 0x1p-24F;

float Half(const std::uint8_t* data, std::size_t index) {
  std::uint16_t bits;
  std::memcpy(&bits, data + 2 * index, 2);
  return _cvtsh_ss(bits);
}

float RoundToHalf(float value) {
  return _cvtsh_ss(_cvtss_sh(value, _MM_FROUND_TO_NEAREST_INT));
}

float Dot(const float* a, const float* b, std::size_t n) {
  float sum = 0.0F;
#pragma omp simd reduction(+ : sum)
  for (std::size_t i = 0; i < n; ++i)
    sum += a[i] * b[i];
  return sum;
}

/// A [tokens][width] matrix.
struct Rows {
  Rows(std::size_t count_in, std::size_t width_in)
      : count(count_in), width(width_in), values(count_in * width_in) {}
  float* operator[](std::size_t row) { return values.data() + row * width; }
  const float* operator[](std::size_t row) const {
    return values.data() + row * width;
  }
  std::size_t count, width;
  std::vector<float> values;
};

void RmsNorm(float* x, std::size_t n, const float* gain, float eps) {
  double sum = 0.0;
  for (std::size_t i = 0; i < n; ++i)
    sum += double{x[i]} * x[i];
  const auto scale =
      static_cast<float>(1.0 / std::sqrt(sum / static_cast<double>(n) + eps));
  for (std::size_t i = 0; i < n; ++i)
    x[i] *= scale * (gain != nullptr ? gain[i] : 1.0F);
}

void RmsNorm(Rows& x, const std::vector<float>& gain, float eps) {
  for (std::size_t t = 0; t < x.count; ++t)
    RmsNorm(x[t], x.width, gain.data(), eps);
}

void Quantize(Rows& x, const ReferenceOptions& options) {
  if (!options.int8_activations)
    return;
  for (std::size_t t = 0; t < x.count; ++t)
    QuantizeActivations({x[t], x.width});
}

template<typename Matrix>
Rows MultiplyBy(const Matrix& matrix, const Rows& x) {
  if (x.width != matrix.cols)
    throw std::logic_error("reference: projection width mismatch");
  Rows y(x.count, matrix.rows);
#pragma omp parallel
  {
    std::vector<float> weights(matrix.cols);
#pragma omp for schedule(static)
    for (std::int64_t row = 0; row < std::int64_t{matrix.rows}; ++row) {
      DecodeRow(matrix, static_cast<std::uint32_t>(row), weights.data());
      for (std::size_t t = 0; t < x.count; ++t)
        y[t][row] = Dot(weights.data(), x[t], matrix.cols);
    }
  }
  return y;
}

Rows Multiply(const PackedMatrix& matrix, const Rows& x) {
  return MultiplyBy(matrix, x);
}

/// A layer's matrix of whichever kind the model has.
struct Projections {
  bool gguf;
  [[nodiscard]] Rows operator()(const PackedMatrix& packed,
                                const GgmlMatrix& ggml, const Rows& x) const {
    return gguf ? MultiplyBy(ggml, x) : MultiplyBy(packed, x);
  }
};

/// Rotary embedding of one head at `position`: half-split, or of adjacent
/// components when `interleaved`.
void Rotate(float* head, std::uint32_t dim, std::size_t position, float theta,
            bool interleaved = false) {
  const std::uint32_t half = dim / 2;
  for (std::uint32_t i = 0; i < half; ++i) {
    const double angle = static_cast<double>(position) *
                         std::pow(double{theta}, -double(i) / half);
    const auto c = static_cast<float>(std::cos(angle));
    const auto s = static_cast<float>(std::sin(angle));
    float& low = head[interleaved ? 2 * i : i];
    float& high = head[interleaved ? 2 * i + 1 : i + half];
    const float a = low;
    const float b = high;
    low = a * c - b * s;
    high = b * c + a * s;
  }
}

Rows Attention(const Config& c, const LayerWeights& w, std::uint32_t layer,
               Rows x, const ReferenceOptions& options) {
  Quantize(x, options);
  const Projections multiply{!c.qat_rounding};
  Rows q = multiply(w.q, w.ggml.q, x);
  Rows k = multiply(w.k, w.ggml.k, x);
  Rows v = multiply(w.v, w.ggml.v, x);
  const Rows gate = multiply(w.attn_gate, w.ggml.attn_gate, x);
  const std::uint32_t dim = c.head_dim;
  for (std::size_t t = 0; t < x.count; ++t) {
    for (std::uint32_t h = 0; h < c.num_heads; ++h) {
      float* head = q[t] + std::size_t{h} * dim;
      RmsNorm(head, dim, w.q_norm.empty() ? nullptr : w.q_norm.data(),
              c.rms_eps);
      for (std::uint32_t i = 0; i < dim; ++i)
        head[i] *= c.qk_scale;
      if (c.IsSliding(layer))
        Rotate(head, dim, t, c.rope_theta[layer], c.interleaved_rope);
    }
    for (std::uint32_t h = 0; h < c.num_kv_heads; ++h) {
      float* head = k[t] + std::size_t{h} * dim;
      RmsNorm(head, dim, w.k_norm.empty() ? nullptr : w.k_norm.data(),
              c.rms_eps);
      if (c.IsSliding(layer))
        Rotate(head, dim, t, c.rope_theta[layer], c.interleaved_rope);
    }
    if (!c.IsSliding(layer) && options.int4_global_kv) {
      QuantizeKv({k[t], k.width});
      QuantizeKv({v[t], v.width});
    }
  }

  if (options.half_attention) {
    for (Rows* rows : {&q, &k, &v}) {
      for (float& value : rows->values)
        value = RoundToHalf(value);
    }
  }

  Rows out(x.count, c.QDim());
  const std::uint32_t share = c.num_heads / c.num_kv_heads;
  const float scale = 1.0F / std::sqrt(static_cast<float>(dim));
#pragma omp parallel for schedule(dynamic)
  for (std::int64_t t = 0; t < static_cast<std::int64_t>(x.count); ++t) {
    const std::int64_t first =
        c.IsSliding(layer)
            ? std::max<std::int64_t>(0, t + 1 - std::int64_t{c.sliding_window})
            : 0;
    std::vector<float> score(static_cast<std::size_t>(t + 1 - first));
    for (std::uint32_t h = 0; h < c.num_heads; ++h) {
      const std::size_t kv = std::size_t{h / share} * dim;
      const float* query = q[t] + std::size_t{h} * dim;
      float top = -INFINITY;
      for (std::int64_t s = first; s <= t; ++s) {
        score[s - first] = scale * Dot(query, k[s] + kv, dim);
        top = std::max(top, score[s - first]);
      }
      double total = 0.0;
      for (float& value : score) {
        value = std::exp(value - top);
        total += value;
      }
      float* result = out[t] + std::size_t{h} * dim;
      for (std::int64_t s = first; s <= t; ++s) {
        const auto p = static_cast<float>(score[s - first] / total);
        const float* value = v[s] + kv;
        for (std::uint32_t i = 0; i < dim; ++i)
          result[i] += p * value[i];
      }
    }
    for (std::uint32_t i = 0; i < c.QDim(); ++i)
      out[t][i] /= 1.0F + std::exp(-gate[t][i]);
  }
  Quantize(out, options);
  return multiply(w.o, w.ggml.o, out);
}

Rows FeedForward(const Config& c, const LayerWeights& w, Rows x,
                 const ReferenceOptions& options) {
  Quantize(x, options);
  const Projections multiply{!c.qat_rounding};
  const Rows gate = multiply(w.ffn_gate, w.ggml.ffn_gate, x);
  Rows hidden = multiply(w.ffn_up, w.ggml.ffn_up, x);
  for (std::size_t i = 0; i < hidden.values.size(); ++i) {
    const float g = gate.values[i];
    hidden.values[i] *= g / (1.0F + std::exp(-g));
  }
  Quantize(hidden, options);
  return multiply(w.ffn_down, w.ggml.ffn_down, hidden);
}

void Add(Rows& x, const Rows& y) {
  for (std::size_t i = 0; i < x.values.size(); ++i)
    x.values[i] += y.values[i];
}

float Brain(const std::uint8_t* data, std::size_t index) {
  std::uint16_t bits;
  std::memcpy(&bits, data + 2 * index, 2);
  return std::bit_cast<float>(std::uint32_t{bits} << 16U);
}

/// `value` rounded to bfloat16, ties to even.
float RoundBrain(float value) {
  const auto bits = std::bit_cast<std::uint32_t>(value);
  return std::bit_cast<float>((bits + 0x7FFFU + (bits >> 16U & 1U)) &
                              0xFFFF0000U);
}

/// y = x M^T for a bfloat16 M of `rows` rows, with x rounded to bfloat16 as in
/// training.
Rows MultiplyBrain(const std::uint8_t* matrix, std::uint32_t rows, Rows x) {
  std::ranges::transform(x.values, x.values.begin(), RoundBrain);
  Rows y(x.count, rows);
#pragma omp parallel
  {
    std::vector<float> weights(x.width);
#pragma omp for schedule(static)
    for (std::int64_t row = 0; row < std::int64_t{rows}; ++row) {
      for (std::size_t i = 0; i < x.width; ++i)
        weights[i] = Brain(matrix, std::size_t(row) * x.width + i);
      for (std::size_t t = 0; t < x.count; ++t)
        y[t][row] = Dot(weights.data(), x[t], x.width);
    }
  }
  return y;
}

/// One side of a drafter convolution over the block's rows.
Rows Convolve(const DraftConfig& c, const DraftConv& conv, const Rows& dynamic,
              const Rows& x, std::uint32_t side) {
  Rows y(x.count, x.width);
  for (std::uint32_t tap = 0; tap < kConvTaps; ++tap) {
    const std::size_t part = side * kConvTaps + tap;
    for (std::size_t t = tap; t < x.count; ++t) {
      for (std::size_t i = 0; i < x.width; ++i) {
        const float weight =
            dynamic[t][part * c.ConvGroups() + i / c.conv_group] +
            Brain(conv.base, part * x.width + i);
        y[t][i] += weight * x[t - tap][i];
      }
    }
  }
  return y;
}

}  // namespace

void DecodeRow(const PackedMatrix& matrix, std::uint32_t row, float* out) {
  const std::size_t groups = matrix.cols / kGroupSize;
  const std::uint8_t* codes =
      matrix.codes + std::size_t{row} * (matrix.cols / 2);
  for (std::size_t g = 0; g < groups; ++g) {
    const float scale = Half(matrix.scale, row * groups + g);
    const float offset = Half(matrix.offset, row * groups + g);
    float table[16];
    for (int code = 0; code < 16; ++code)
      table[code] = (static_cast<float>(code) + offset) * scale;
    for (std::size_t i = 0; i < kGroupSize / 2; ++i) {
      const std::uint8_t byte = codes[g * (kGroupSize / 2) + i];
      *out++ = table[byte & 0x0FU];
      *out++ = table[byte >> 4U];
    }
  }
}

void DecodeRow(const GgmlMatrix& matrix, std::uint32_t row, float* out) {
  if (!quant::DequantizeRow(matrix.type, matrix.data + row * matrix.RowBytes(),
                            out, matrix.cols))
    throw std::runtime_error("reference: cannot decode a GGUF row");
}

void QuantizeActivations(std::span<float> row) {
  float top = 0.0F;
  for (const float value : row)
    top = std::max(top, std::fabs(value));
  const float scale = RoundToHalf(std::max(top / 127.0F, kMinScale));
  for (float& value : row)
    value = std::clamp(std::nearbyint(value / scale), -127.0F, 127.0F) * scale;
}

void QuantizeKv(std::span<float> row) {
  constexpr std::size_t kGroup = 32;
  if (row.size() % kGroup != 0)
    throw std::logic_error("reference: KV width is not a multiple of 32");
  for (std::size_t at = 0; at < row.size(); at += kGroup) {
    const auto group = row.subspan(at, kGroup);
    const auto [low, high] = std::ranges::minmax(group);
    const float span = high - low > 0.0F ? high - low : std::fabs(high);
    float scale = RoundToHalf(std::max(span / 15.0F, kMinScale));
    float offset = RoundToHalf(low / scale);
    if (!std::isfinite(offset)) {
      // A nearly constant group far from zero: low / scale does not fit in
      // binary16. Widen the scale until it does.
      scale = RoundToHalf(std::max(std::fabs(low) * 0x1p-15F, kMinScale));
      offset = RoundToHalf(low / scale);
    }
    for (float& value : group) {
      const float code =
          std::clamp(std::nearbyint(value / scale - offset), 0.0F, 15.0F);
      value = (code + offset) * scale;
    }
  }
}

std::vector<float> ReferenceLogits(const ModelWeights& model,
                                   std::span<const std::int32_t> tokens,
                                   const ReferenceOptions& requested) {
  const Config& c = model.config;
  // GGUF weights were not trained with the rounding.
  ReferenceOptions options = requested;
  if (!c.qat_rounding) {
    options.int8_activations = false;
    options.int4_global_kv = false;
  }
  const Projections multiply{!c.qat_rounding};
  Rows x(tokens.size(), c.hidden_size);
  for (std::size_t t = 0; t < tokens.size(); ++t) {
    if (tokens[t] < 0 || std::uint32_t(tokens[t]) >= c.vocab_size)
      throw std::invalid_argument("reference: token outside the vocabulary");
    if (c.qat_rounding)
      DecodeRow(model.embedding, static_cast<std::uint32_t>(tokens[t]), x[t]);
    else
      DecodeRow(model.ggml_embedding, static_cast<std::uint32_t>(tokens[t]),
                x[t]);
    RmsNorm(x[t], x.width, nullptr, c.rms_eps);
  }
  for (std::uint32_t i = 0; i < c.num_layers; ++i) {
    const LayerWeights& w = model.layers[i];
    Rows h = x;
    RmsNorm(h, w.attn_norm, c.rms_eps);
    h = Attention(c, w, i, std::move(h), options);
    RmsNorm(h, w.post_attn_norm, c.post_norm_eps);
    Add(x, h);
    h = x;
    RmsNorm(h, w.ffn_norm, c.rms_eps);
    h = FeedForward(c, w, std::move(h), options);
    RmsNorm(h, w.post_ffn_norm, c.post_norm_eps);
    Add(x, h);
    if (options.residuals != nullptr)
      options.residuals->push_back(x.values);
  }
  RmsNorm(x, model.output_norm, c.rms_eps);
  Quantize(x, options);
  Rows logits = multiply(model.lm_head, model.ggml_lm_head, x);
  for (float& value : logits.values) {
    value = c.final_logit_softcap *
            std::tanh(value * c.output_multiplier / c.final_logit_softcap);
  }
  return std::move(logits.values);
}

DraftReference::DraftReference(const ModelWeights& target,
                               const DraftWeights& draft,
                               std::span<const float> features,
                               bool int8_activations)
    : target_(target), draft_(draft), int8_(int8_activations) {
  const DraftConfig& c = draft.config;
  const ReferenceOptions options{.int8_activations = int8_};
  Rows x(features.size() / draft.fuse.cols, draft.fuse.cols);
  if (x.values.size() != features.size())
    throw std::invalid_argument("reference: feature width mismatch");
  std::ranges::copy(features, x.values.begin());
  if (int8_) {
    for (std::size_t t = 0; t < x.count; ++t) {
      for (std::size_t at = 0; at < x.width; at += c.hidden_size)
        QuantizeActivations({x[t] + at, c.hidden_size});
    }
  }
  Rows h = Multiply(draft.fuse, x);
  RmsNorm(h, draft.context_norm, c.rms_eps);
  Quantize(h, options);
  for (const DraftLayerWeights& w : draft.layers) {
    Rows k = Multiply(w.k, h);
    Rows v = Multiply(w.v, h);
    for (std::size_t t = 0; t < k.count; ++t) {
      for (std::uint32_t head = 0; head < c.num_kv_heads; ++head) {
        float* key = k[t] + std::size_t{head} * c.head_dim;
        RmsNorm(key, c.head_dim, w.k_norm.data(), c.rms_eps);
        Rotate(key, c.head_dim, t, c.rope_theta);
      }
    }
    context_.push_back({std::move(k.values), std::move(v.values)});
  }
}

DraftReference::Block DraftReference::Draft(std::size_t position,
                                            std::int32_t anchor) const {
  const DraftConfig& c = draft_.config;
  const ReferenceOptions options{.int8_activations = int8_};
  const std::uint32_t dim = c.head_dim;
  const std::uint32_t share = c.num_heads / c.num_kv_heads;
  Rows x(c.block_size, c.hidden_size);
  for (std::size_t t = 0; t < x.count; ++t)
    DecodeRow(target_.embedding,
              static_cast<std::uint32_t>(t == 0 ? anchor : c.mask_token), x[t]);
  const std::size_t first =
      position + 1 > c.sliding_window ? position + 1 - c.sliding_window : 0;
  for (std::size_t layer = 0; layer < draft_.layers.size(); ++layer) {
    const DraftLayerWeights& w = draft_.layers[layer];
    Rows h = x;
    RmsNorm(h, w.attn_norm, c.rms_eps);
    const std::uint32_t projected = 2 * kConvTaps * c.ConvGroups();
    Rows dynamic = MultiplyBrain(w.attn_conv.projection, projected, h);
    h = Convolve(c, w.attn_conv, dynamic, h, 0);
    Quantize(h, options);
    Rows q = Multiply(w.q, h);
    Rows k = Multiply(w.k, h);
    const Rows v = Multiply(w.v, h);
    for (std::size_t t = 0; t < x.count; ++t) {
      for (std::uint32_t head = 0; head < c.num_heads; ++head) {
        float* query = q[t] + std::size_t{head} * dim;
        RmsNorm(query, dim, w.q_norm.data(), c.rms_eps);
        Rotate(query, dim, position + t, c.rope_theta);
      }
      for (std::uint32_t head = 0; head < c.num_kv_heads; ++head) {
        float* key = k[t] + std::size_t{head} * dim;
        RmsNorm(key, dim, w.k_norm.data(), c.rms_eps);
        Rotate(key, dim, position + t, c.rope_theta);
      }
    }
    const Kv& context = context_[layer];
    Rows out(x.count, c.QDim());
#pragma omp parallel for schedule(static)
    for (std::int64_t t = 0; t < static_cast<std::int64_t>(x.count); ++t) {
      std::vector<float> score(position + x.count - first);
      for (std::uint32_t head = 0; head < c.num_heads; ++head) {
        const std::size_t kv = std::size_t{head / share} * dim;
        const auto row = [&](const std::vector<float>& before,
                             const Rows& block, std::size_t s) {
          return (s < position ? before.data() + s * c.KvDim()
                               : block[s - position]) +
                 kv;
        };
        const float* query = q[t] + std::size_t{head} * dim;
        float top = -INFINITY;
        for (std::size_t s = first; s < position + x.count; ++s) {
          score[s - first] = Dot(query, row(context.k, k, s), dim) /
                             std::sqrt(static_cast<float>(dim));
          top = std::max(top, score[s - first]);
        }
        double total = 0.0;
        for (float& value : score) {
          value = std::exp(value - top);
          total += value;
        }
        float* result = out[t] + std::size_t{head} * dim;
        for (std::size_t s = first; s < position + x.count; ++s) {
          const auto p = static_cast<float>(score[s - first] / total);
          const float* value = row(context.v, v, s);
          for (std::uint32_t i = 0; i < dim; ++i)
            result[i] += p * value[i];
        }
      }
    }
    Quantize(out, options);
    Add(x, Convolve(c, w.attn_conv, dynamic, Multiply(w.o, out), 1));

    h = x;
    RmsNorm(h, w.ffn_norm, c.rms_eps);
    dynamic = MultiplyBrain(w.ffn_conv.projection, projected, h);
    h = Convolve(c, w.ffn_conv, dynamic, h, 0);
    Quantize(h, options);
    const Rows gate = Multiply(w.ffn_gate, h);
    Rows hidden = Multiply(w.ffn_up, h);
    for (std::size_t i = 0; i < hidden.values.size(); ++i)
      hidden.values[i] *= gate.values[i] / (1.0F + std::exp(-gate.values[i]));
    Quantize(hidden, options);
    Add(x, Convolve(c, w.ffn_conv, dynamic, Multiply(w.ffn_down, hidden), 1));
  }
  RmsNorm(x, draft_.output_norm, c.rms_eps);
  const Rows condition = MultiplyBrain(draft_.selector, c.rank, x);
  Quantize(x, options);
  const Rows logits = Multiply(target_.lm_head, x);

  Block out;
  std::vector<std::int32_t> order(c.vocab_size);
  std::vector<std::int32_t> before(c.top_k, anchor);
  for (std::size_t t = 1; t < x.count; ++t) {
    std::iota(order.begin(), order.end(), 0);
    std::ranges::partial_sort(
        order, order.begin() + c.top_k, [&](std::int32_t a, std::int32_t b) {
          return logits[t][a] != logits[t][b] ? logits[t][a] > logits[t][b]
                                              : a < b;
        });
    const std::vector<std::int32_t> best(order.begin(),
                                         order.begin() + c.top_k);
    for (const std::int32_t previous : before) {
      for (const std::int32_t next : best) {
        float score = logits[t][next];
        for (std::uint32_t r = 0; r < c.rank; ++r)
          score +=
              condition[t][r] *
              Brain(draft_.predecessor, std::size_t(previous) * c.rank + r) *
              Brain(draft_.successor, std::size_t(next) * c.rank + r);
        out.scores.push_back(score);
      }
    }
    out.candidates.insert(out.candidates.end(), best.begin(), best.end());
    before = best;
  }
  return out;
}

}  // namespace gufo::models::muse_glimmer
