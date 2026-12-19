#include "vision/resize.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace gufo::models::muse_glimmer::vision {
namespace {

constexpr int kPrecision = 22;  ///< Fraction bits of Pillow's coefficients.
constexpr std::int32_t kRounding = 1 << (kPrecision - 1);

double Sinc(double x) {
  if (x == 0.0)
    return 1.0;
  x *= std::numbers::pi;
  return std::sin(x) / x;
}
double Lanczos(double x) {
  return -3.0 <= x && x < 3.0 ? Sinc(x) * Sinc(x / 3.0) : 0.0;
}

/// The input pixels an output pixel sums.
struct Filter {
  std::size_t begin;
  std::vector<std::int32_t> weights;
};

std::vector<Filter> Filters(std::uint32_t input, std::uint32_t output) {
  const double scale = static_cast<double>(input) / output;
  const double antialias = std::max(scale, 1.0);
  const double support = 3.0 * antialias;
  std::vector<Filter> filters;
  filters.reserve(output);
  std::vector<double> values;
  for (std::uint32_t i = 0; i < output; ++i) {
    const double center = (i + 0.5) * scale;
    const int begin = std::max(0, static_cast<int>(center - support + 0.5));
    const int end = std::min(static_cast<int>(input),
                             static_cast<int>(center + support + 0.5));
    values.clear();
    double sum = 0.0;
    for (int x = begin; x < end; ++x) {
      values.push_back(Lanczos((x - center + 0.5) * (1.0 / antialias)));
      sum += values.back();
    }
    Filter filter{static_cast<std::size_t>(begin), {}};
    for (const double value : values) {
      const double scaled =
          (sum != 0.0 ? value / sum : value) * (1 << kPrecision);
      filter.weights.push_back(static_cast<std::int32_t>(
          scaled < 0.0 ? scaled - 0.5 : scaled + 0.5));
    }
    filters.push_back(std::move(filter));
  }
  return filters;
}

std::uint8_t Pixel(std::int32_t sum) {
  return static_cast<std::uint8_t>(std::clamp(sum >> kPrecision, 0, 255));
}

}  // namespace

TokenGrid GridFor(std::uint32_t width, std::uint32_t height,
                  std::uint32_t token_pixels, std::uint32_t max_tokens) {
  if (width == 0 || height == 0)
    throw std::invalid_argument("the image is empty");
  // The released processor's order of operations, in the same precision.
  double down = static_cast<double>(height) / token_pixels;
  double across = static_cast<double>(width) / token_pixels;
  const double ratio = across / down;
  if (down * across > max_tokens) {
    down = std::sqrt(max_tokens / ratio);
    across = down * ratio;
  }
  const double shape = static_cast<double>(height) / width;
  TokenGrid best;
  double best_distance = 0.0;
  for (const double h : {std::ceil(down), std::floor(down)}) {
    for (const double w : {std::ceil(across), std::floor(across)}) {
      if (h < 1.0 || w < 1.0 || h * w > max_tokens)
        continue;
      const double distance = std::abs(h / w - shape);
      if (best.width == 0 || distance < best_distance) {
        best = {static_cast<std::uint32_t>(w), static_cast<std::uint32_t>(h)};
        best_distance = distance;
      }
    }
  }
  if (best.width != 0)
    return best;
  // Too long for one token across it: the long side takes what is left.
  const auto side = [&](double ideal) {
    return static_cast<std::uint32_t>(std::clamp(
        std::nearbyint(ideal), 1.0, static_cast<double>(max_tokens)));
  };
  return {side(across), side(down)};
}

core::Image ResizeLanczos(const core::Image& image, std::uint32_t width,
                          std::uint32_t height) {
  if (image.width == 0 || image.height == 0 || width == 0 || height == 0 ||
      image.pixels.size() != std::size_t{image.width} * image.height * 3)
    throw std::invalid_argument("invalid image resize");
  if (width == image.width && height == image.height)
    return image;
  const auto columns = Filters(image.width, width);
  const auto rows = Filters(image.height, height);
  const std::size_t in_stride = std::size_t{image.width} * 3;
  const std::size_t stride = std::size_t{width} * 3;

  std::vector<std::uint8_t> narrowed(stride * image.height);
  for (std::size_t y = 0; y < image.height; ++y) {
    const std::uint8_t* in = image.pixels.data() + y * in_stride;
    std::uint8_t* out = narrowed.data() + y * stride;
    for (const Filter& filter : columns) {
      std::int32_t sum[3] = {kRounding, kRounding, kRounding};
      const std::uint8_t* pixel = in + filter.begin * 3;
      for (const std::int32_t weight : filter.weights) {
        for (int c = 0; c < 3; ++c)
          sum[c] += weight * pixel[c];
        pixel += 3;
      }
      for (const std::int32_t value : sum)
        *out++ = Pixel(value);
    }
  }
  core::Image out{width, height, std::vector<std::uint8_t>(stride * height)};
  std::vector<std::int32_t> sums(stride);
  for (std::size_t y = 0; y < height; ++y) {
    std::ranges::fill(sums, kRounding);
    const Filter& filter = rows[y];
    for (std::size_t i = 0; i < filter.weights.size(); ++i) {
      const std::uint8_t* in = narrowed.data() + (filter.begin + i) * stride;
      const std::int32_t weight = filter.weights[i];
      for (std::size_t x = 0; x < stride; ++x)
        sums[x] += weight * in[x];
    }
    std::ranges::transform(
        sums, out.pixels.begin() + static_cast<std::ptrdiff_t>(y * stride),
        Pixel);
  }
  return out;
}

}  // namespace gufo::models::muse_glimmer::vision
