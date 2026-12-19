#include "vision/reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "vision/geometry.hpp"

namespace gufo::models::muse_glimmer::vision {
namespace {

/// A [count][width] matrix.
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

float Dot(const float* a, const float* b, std::size_t n) {
  float sum = 0.0F;
#pragma omp simd reduction(+ : sum)
  for (std::size_t i = 0; i < n; ++i)
    sum += a[i] * b[i];
  return sum;
}

template<class Matrix>
Rows Multiply(const Matrix& matrix, const Rows& x) {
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

Rows Multiply(const VisionLinear& linear, const Rows& x) {
  Rows y = Multiply(linear.weight, x);
  for (std::size_t t = 0; t < y.count; ++t) {
    for (std::size_t i = 0; i < y.width; ++i)
      y[t][i] += linear.bias[i];
  }
  return y;
}

void LayerNorm(Rows& x, const VisionNorm& norm, float eps) {
  const auto n = static_cast<double>(x.width);
  for (std::size_t t = 0; t < x.count; ++t) {
    double sum = 0.0;
    for (std::size_t i = 0; i < x.width; ++i)
      sum += x[t][i];
    const double mean = sum / n;
    double variance = 0.0;
    for (std::size_t i = 0; i < x.width; ++i)
      variance += (x[t][i] - mean) * (x[t][i] - mean);
    const double scale = 1.0 / std::sqrt(variance / n + double{eps});
    for (std::size_t i = 0; i < x.width; ++i) {
      x[t][i] = static_cast<float>((x[t][i] - mean) * scale) * norm.weight[i] +
                norm.bias[i];
    }
  }
}

void Gelu(Rows& x) {
#pragma omp parallel for schedule(static)
  for (std::int64_t i = 0; i < static_cast<std::int64_t>(x.values.size());
       ++i) {
    const double v = x.values[static_cast<std::size_t>(i)];
    x.values[static_cast<std::size_t>(i)] =
        static_cast<float>(0.5 * v * std::erfc(-v * std::sqrt(0.5)));
  }
}

/// Rotates a head of the patch in column `x`, row `y`: component i pairs with
/// i + head_dim / 2, and the first half of the pairs turns with the column.
void Rotate(float* head, const VisionConfig& c, std::uint32_t x,
            std::uint32_t y) {
  const std::uint32_t pairs = c.HeadDim() / 2;
  const std::uint32_t each = pairs / 2;
  for (std::uint32_t p = 0; p < pairs; ++p) {
    const double position = (p < each ? x : y) + 1.0;
    const double angle =
        position * std::pow(double{c.rope_theta}, -double(p % each) / each);
    const auto cosine = static_cast<float>(std::cos(angle));
    const auto sine = static_cast<float>(std::sin(angle));
    const float a = head[p];
    const float b = head[p + pairs];
    head[p] = a * cosine - b * sine;
    head[p + pairs] = b * cosine + a * sine;
  }
}

Rows Attention(const VisionConfig& c, const VisionLayer& layer,
               const Geometry& geometry, const Rows& x, bool full) {
  Rows q = Multiply(layer.q, x);
  Rows k = Multiply(layer.k, x);
  const Rows v = Multiply(layer.v, x);
  const std::size_t dim = c.HeadDim();
#pragma omp parallel for schedule(static)
  for (std::int64_t i = 0; i < static_cast<std::int64_t>(x.count); ++i) {
    const std::uint32_t patch = geometry.order[static_cast<std::size_t>(i)];
    for (std::size_t h = 0; h < c.num_heads; ++h) {
      for (Rows* rows : {&q, &k})
        Rotate((*rows)[static_cast<std::size_t>(i)] + h * dim, c,
               patch % geometry.width, patch / geometry.width);
    }
  }
  const float scale = 1.0F / std::sqrt(static_cast<float>(dim));
  Rows out(x.count, x.width);
  const std::vector<std::uint32_t> everything{0, geometry.patches()};
  const auto& windows = full ? everything : geometry.windows;
  for (std::size_t w = 0; w + 1 < windows.size(); ++w) {
    const std::size_t first = windows[w];
    const std::size_t end = windows[w + 1];
#pragma omp parallel
    {
      std::vector<float> scores(end - first);
#pragma omp for schedule(static)
      for (std::int64_t i = static_cast<std::int64_t>(first);
           i < static_cast<std::int64_t>(end); ++i) {
        for (std::size_t h = 0; h < c.num_heads; ++h) {
          const std::size_t at = h * dim;
          for (std::size_t j = first; j < end; ++j)
            scores[j - first] = Dot(q[i] + at, k[j] + at, dim) * scale;
          const float top = *std::ranges::max_element(scores);
          double total = 0.0;
          for (float& score : scores) {
            score = std::exp(score - top);
            total += score;
          }
          float* to = out[i] + at;
          for (std::size_t j = first; j < end; ++j) {
            const auto weight = static_cast<float>(scores[j - first] / total);
            for (std::size_t d = 0; d < dim; ++d)
              to[d] += weight * v[j][at + d];
          }
        }
      }
    }
  }
  return Multiply(layer.o, out);
}

void Add(Rows& x, const Rows& y) {
  for (std::size_t i = 0; i < x.values.size(); ++i)
    x.values[i] += y.values[i];
}

Rows InRasterOrder(const Rows& x, const Geometry& geometry) {
  Rows out(x.count, x.width);
  for (std::size_t i = 0; i < x.count; ++i)
    std::copy_n(x[i], x.width, out[geometry.order[i]]);
  return out;
}

}  // namespace

std::vector<float> ReferenceEncode(const VisionWeights& model,
                                   const core::Image& image,
                                   std::vector<std::vector<float>>* residuals) {
  const VisionConfig& c = model.config;
  const Geometry geometry(c, image.width, image.height);
  Rows x(geometry.patches(), c.hidden_size);
  std::vector<float> patch(c.PatchValues());
  for (std::size_t i = 0; i < x.count; ++i) {
    const std::uint32_t n = geometry.order[i];
    const std::size_t left = std::size_t{n % geometry.width} * c.patch_size;
    const std::size_t top = std::size_t{n / geometry.width} * c.patch_size;
    for (std::size_t e = 0; e < patch.size(); ++e) {
      const std::size_t column = left + e % c.patch_size;
      const std::size_t row = top + e / c.patch_size % c.patch_size;
      const std::size_t channel = e / (c.patch_size * c.patch_size);
      patch[e] =
          static_cast<float>(
              image
                  .pixels[(row * image.width + column) * kChannels + channel]) /
              127.5F -
          1.0F;
    }
    for (std::size_t d = 0; d < x.width; ++d) {
      x[i][d] = Dot(model.patch.data() + d * patch.size(), patch.data(),
                    patch.size());
      for (const auto& tap : geometry.taps[n])
        x[i][d] += tap.weight * model.positions[tap.row * x.width + d];
    }
  }
  LayerNorm(x, model.norm_pre, c.norm_eps);
  const auto keep = [&] {
    if (residuals != nullptr)
      residuals->push_back(InRasterOrder(x, geometry).values);
  };
  keep();
  for (std::uint32_t l = 0; l < c.num_layers; ++l) {
    const VisionLayer& layer = model.layers[l];
    Rows h = x;
    LayerNorm(h, layer.norm1, c.norm_eps);
    Add(x, Attention(c, layer, geometry, h, c.full[l] != 0));
    h = x;
    LayerNorm(h, layer.norm2, c.norm_eps);
    h = Multiply(layer.up, h);
    Gelu(h);
    Add(x, Multiply(layer.down, h));
    keep();
  }
  x = InRasterOrder(x, geometry);
  LayerNorm(x, model.norm_post, c.norm_eps);

  // A token's columns take turns between its patches.
  const std::size_t merge = c.merge_size;
  const std::size_t across = geometry.width / merge;
  Rows merged(x.count / (merge * merge), c.MergedSize());
  for (std::size_t t = 0; t < merged.count; ++t) {
    for (std::size_t s = 0; s < merge * merge; ++s) {
      const std::size_t row = t / across * merge + s / merge;
      const std::size_t column = t % across * merge + s % merge;
      const float* from = x[row * geometry.width + column];
      for (std::size_t d = 0; d < x.width; ++d)
        merged[t][d * merge * merge + s] = from[d];
    }
  }
  merged = Multiply(model.adapter_in, merged);
  Gelu(merged);
  merged = Multiply(model.adapter_out, merged);
  Gelu(merged);
  merged = Multiply(model.projection, merged);
  for (std::size_t t = 0; t < merged.count; ++t) {
    double sum = 0.0;
    for (std::size_t d = 0; d < merged.width; ++d)
      sum += double{merged[t][d]} * merged[t][d];
    const auto scale = static_cast<float>(
        1.0 / std::sqrt(sum / static_cast<double>(merged.width) +
                        double{c.output_eps}));
    for (std::size_t d = 0; d < merged.width; ++d)
      merged[t][d] *= scale;
  }
  return std::move(merged.values);
}

}  // namespace gufo::models::muse_glimmer::vision
