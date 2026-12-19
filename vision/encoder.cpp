#include "vision/encoder.hpp"

#include <hip/hip_runtime.h>
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "hip/packed_gemv.hpp"
#include "vision/geometry.hpp"
#include "vision/kernels.hpp"
#include "vision/prompt.hpp"

namespace gufo::models::muse_glimmer::vision {
namespace {

/// Rows that go through a matrix at a time, which bounds the scratch.
constexpr std::uint32_t kPassRows = 2048;

void Check(hipError_t status, const char* what) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string("muse_glimmer vision: ") + what +
                             ": " + hipGetErrorString(status));
}

class Buffer {
public:
  Buffer() = default;
  explicit Buffer(std::size_t bytes) : bytes_(bytes) {
    Check(hipMalloc(&data_, bytes), "device memory");
  }
  ~Buffer() {
    if (data_ != nullptr)
      (void)hipFree(data_);
  }
  Buffer(Buffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)),
        bytes_(std::exchange(other.bytes_, 0)) {}
  Buffer& operator=(Buffer&& other) noexcept {
    std::swap(data_, other.data_);
    std::swap(bytes_, other.bytes_);
    return *this;
  }
  template<class T>
  [[nodiscard]] T* As() const {
    return static_cast<T*>(data_);
  }
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }

private:
  void* data_{nullptr};
  std::size_t bytes_{0};
};

template<class T>
Buffer Upload(const std::vector<T>& values) {
  Buffer out(values.size() * sizeof(T));
  Check(hipMemcpy(out.As<void>(), values.data(), out.bytes(),
                  hipMemcpyHostToDevice),
        "upload");
  return out;
}

std::uint32_t PaddedColumns(std::uint32_t columns) {
  return (columns + kGemmTile - 1) / kGemmTile * kGemmTile;
}

[[gnu::target("f16c")]] void Narrow(const float* in, std::uint16_t* out,
                                    std::size_t count) {
  for (std::size_t i = 0; i < count; ++i)
    out[i] =
        static_cast<std::uint16_t>(_cvtss_sh(in[i], _MM_FROUND_TO_NEAREST_INT));
}

/// Binary16 rows as Multiply takes them.
Buffer UploadGrouped(const std::vector<std::uint16_t>& rows, std::size_t cols) {
  std::vector<std::uint16_t> grouped(rows.size());
  rocm::GroupRows(reinterpret_cast<const std::uint8_t*>(rows.data()),
                  reinterpret_cast<std::uint8_t*>(grouped.data()),
                  rows.size() / cols, cols / kGemmTile, 2 * kGemmTile);
  return Upload(grouped);
}

/// The rows of matrices of equal width, one after the other, as binary16.
template<class Matrix>
Buffer UploadHalf(std::initializer_list<const Matrix*> parts) {
  const std::size_t cols = (*parts.begin())->cols;
  std::size_t rows = 0;
  for (const Matrix* part : parts)
    rows += part->rows;
  std::vector<std::uint16_t> half(rows * cols);
  std::uint16_t* at = half.data();
  for (const Matrix* part : parts) {
    const std::uint32_t threads =
        std::clamp(std::thread::hardware_concurrency(), 1U, 16U);
    std::vector<std::jthread> workers;
    for (std::uint32_t w = 0; w < threads; ++w) {
      workers.emplace_back([=] {
        std::vector<float> row(cols);
        for (std::uint32_t r = w; r < part->rows; r += threads) {
          DecodeRow(*part, r, row.data());
          Narrow(row.data(), at + r * cols, cols);
        }
      });
    }
    workers.clear();
    at += part->rows * cols;
  }
  return UploadGrouped(half, cols);
}

struct Norm {
  Norm() = default;
  explicit Norm(const VisionNorm& norm)
      : gain(Upload(norm.weight)), bias(Upload(norm.bias)) {}
  Buffer gain, bias;
};

}  // namespace

struct Encoder::Device {
  struct Layer {
    Norm norm1, norm2;
    Buffer qkv, o, up, down;
    Buffer qkv_bias, o_bias, up_bias, down_bias;
  };

  explicit Device(const VisionWeights& w) : config(w.config) {
    const std::uint32_t values = config.PatchValues();
    const std::uint32_t padded = PaddedColumns(values);
    std::vector<std::uint16_t> rows(std::size_t{config.hidden_size} * padded);
    for (std::size_t r = 0; r < config.hidden_size; ++r)
      Narrow(w.patch.data() + r * values, rows.data() + r * padded, values);
    patch = UploadGrouped(rows, padded);
    positions = Upload(w.positions);
    norm_pre = Norm(w.norm_pre);
    norm_post = Norm(w.norm_post);
    for (const VisionLayer& l : w.layers) {
      std::vector<float> bias = l.q.bias;
      bias.insert(bias.end(), l.k.bias.begin(), l.k.bias.end());
      bias.insert(bias.end(), l.v.bias.begin(), l.v.bias.end());
      layers.push_back(
          {.norm1 = Norm(l.norm1),
           .norm2 = Norm(l.norm2),
           .qkv = UploadHalf({&l.q.weight, &l.k.weight, &l.v.weight}),
           .o = UploadHalf({&l.o.weight}),
           .up = UploadHalf({&l.up.weight}),
           .down = UploadHalf({&l.down.weight}),
           .qkv_bias = Upload(bias),
           .o_bias = Upload(l.o.bias),
           .up_bias = Upload(l.up.bias),
           .down_bias = Upload(l.down.bias)});
    }
    adapter_in = UploadHalf({&w.adapter_in});
    adapter_out = UploadHalf({&w.adapter_out});
    projection = UploadHalf({&w.projection});
    const std::size_t widest =
        std::max({3 * config.hidden_size, config.ffn_size, config.MergedSize(),
                  config.adapter_size, config.output_size, padded});
    wide = Buffer(widest * kPassRows * sizeof(float));
    wide_half = Buffer(widest * kPassRows * sizeof(std::uint16_t));
    // Last: a constructor that throws does not run the destructor.
    Check(hipStreamCreate(&stream), "stream");
  }
  ~Device() {
    if (stream != nullptr) {
      (void)hipStreamSynchronize(stream);
      (void)hipStreamDestroy(stream);
    }
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;

  void Reserve(std::uint32_t slots) {
    const std::size_t values = std::size_t{slots} * config.hidden_size;
    if (x.bytes() >= values * sizeof(float))
      return;
    for (Buffer* buffer : {&x, &half, &heads_q, &heads_k, &heads_v})
      *buffer = Buffer();
    for (Buffer* buffer : {&half, &heads_q, &heads_k, &heads_v})
      *buffer = Buffer(values * sizeof(std::uint16_t));
    // Last, because its size says that all are there.
    x = Buffer(values * sizeof(float));
  }
  [[nodiscard]] std::size_t Bytes() const {
    std::size_t out = 0;
    const auto add = [&](std::initializer_list<const Buffer*> buffers) {
      for (const Buffer* buffer : buffers)
        out += buffer->bytes();
    };
    add({&patch, &positions, &adapter_in, &adapter_out, &projection, &wide,
         &wide_half, &x, &half, &heads_q, &heads_k, &heads_v});
    for (const Layer& l : layers)
      add({&l.qkv, &l.o, &l.up, &l.down});
    return out;
  }

  const VisionConfig& config;
  hipStream_t stream{nullptr};
  Buffer patch, positions;
  Norm norm_pre, norm_post;
  std::vector<Layer> layers;
  Buffer adapter_in, adapter_out, projection;
  /// One pass's rows between two matrices.
  Buffer wide, wide_half;
  /// Every slot's: the residual, a normalized copy that also takes the
  /// attention's output, and the heads.
  Buffer x, half, heads_q, heads_k, heads_v;
};

Encoder::Embedding::Embedding(std::uint32_t rows, std::uint32_t width)
    : rows_(rows), width_(width) {
  void* data = nullptr;
  Check(hipMalloc(&data, std::size_t{rows} * width * sizeof(float)),
        "device memory");
  data_ = static_cast<float*>(data);
}
Encoder::Embedding::~Embedding() {
  (void)hipFree(data_);
}

Encoder::Encoder(std::unique_ptr<VisionWeights> weights)
    : weights_(std::move(weights)) {
  const VisionConfig& c = weights_->config;
  for (const std::uint32_t size : {c.hidden_size, c.ffn_size, c.MergedSize(),
                                   c.adapter_size, c.output_size}) {
    if (size % kGemmTile != 0)
      throw std::invalid_argument(
          "the GPU kernels do not support this image encoder");
  }
  if (c.HeadDim() != kHeadDim)
    throw std::invalid_argument(
        "the GPU kernels do not support this image encoder");
}
Encoder::~Encoder() = default;

std::size_t Encoder::ResidentBytes() const noexcept {
  return resident_.load(std::memory_order_relaxed);
}

std::size_t Encoder::MaxBytes() const noexcept {
  const VisionConfig& c = weights_->config;
  const std::size_t hidden = c.hidden_size;
  const std::size_t values =
      c.num_layers * hidden * (4 * hidden + 2 * std::size_t{c.ffn_size}) +
      std::size_t{c.adapter_size} *
          (c.MergedSize() + c.adapter_size + c.output_size);
  const std::size_t tokens = kMaxImageTokens;
  // The residual and four copies of it as binary16, then the passes' rows.
  return values * sizeof(std::uint16_t) +
         tokens * c.merge_size * c.merge_size * hidden * 12 +
         std::size_t{kPassRows} * c.ffn_size * 6 +
         tokens * c.output_size * sizeof(float);
}

std::unique_ptr<Encoder::Embedding> Encoder::Encode(const core::Image& image,
                                                    const Control& control) {
  const VisionConfig& c = weights_->config;
  const Geometry geometry(c, image.width, image.height);
  if (image.pixels.size() !=
      std::size_t{image.width} * image.height * kChannels)
    throw std::invalid_argument("invalid image");
  if (!device_)
    device_ = std::make_unique<Device>(*weights_);
  Device& d = *device_;

  // Slots: the patches window after window, each padded to whole tiles.
  std::vector<std::uint32_t> order;
  std::vector<uint2> windows;
  std::vector<std::uint32_t> slot_of(geometry.patches());
  for (std::size_t w = 0; w + 1 < geometry.windows.size(); ++w) {
    const auto first = static_cast<std::uint32_t>(order.size());
    for (std::uint32_t i = geometry.windows[w]; i < geometry.windows[w + 1];
         ++i) {
      slot_of[geometry.order[i]] = static_cast<std::uint32_t>(order.size());
      order.push_back(geometry.order[i]);
    }
    while (order.size() % kSlotTile != 0)
      order.push_back(kNoPatch);
    const auto end = static_cast<std::uint32_t>(order.size());
    windows.resize(end / kSlotTile, uint2{first, end});
  }
  const auto slots = static_cast<std::uint32_t>(order.size());
  std::vector<PositionTap> taps(std::size_t{slots} * 4, PositionTap{0, 0.0F});
  for (std::uint32_t s = 0; s < slots; ++s) {
    for (std::size_t i = 0; order[s] != kNoPatch && i < 4; ++i) {
      const auto& tap = geometry.taps[order[s]][i];
      taps[std::size_t{s} * 4 + i] = {tap.row, tap.weight};
    }
  }
  const std::uint32_t longest = std::max(geometry.width, geometry.height);
  std::vector<float2> turns;
  turns.reserve(std::size_t{longest} * kAxisPairs);
  for (std::uint32_t p = 0; p < longest; ++p) {
    for (std::uint32_t i = 0; i < kAxisPairs; ++i) {
      const double angle =
          (p + 1.0) * std::pow(double{c.rope_theta}, -double(i) / kAxisPairs);
      turns.push_back({static_cast<float>(std::cos(angle)),
                       static_cast<float>(std::sin(angle))});
    }
  }
  const Buffer pixels = Upload(image.pixels);
  const Buffer order_at = Upload(order);
  const Buffer slots_at = Upload(slot_of);
  const Buffer windows_at = Upload(windows);
  const Buffer taps_at = Upload(taps);
  const Buffer turns_at = Upload(turns);
  d.Reserve(slots);
  resident_.store(d.Bytes(), std::memory_order_relaxed);

  const std::size_t width = c.hidden_size;
  auto* const x = d.x.As<float>();
  auto* const half = d.half.As<std::uint16_t>();
  auto* const wide = d.wide.As<float>();
  auto* const wide_half = d.wide_half.As<std::uint16_t>();
  const auto* const raster = order_at.As<const std::uint32_t>();
  const AttentionRows heads{d.heads_q.As<std::uint16_t>(),
                            d.heads_k.As<std::uint16_t>(),
                            d.heads_v.As<std::uint16_t>(), slots};
  const auto passes = [](std::uint32_t rows, const auto& pass) {
    for (std::uint32_t first = 0; first < rows; first += kPassRows)
      pass(first, std::min(kPassRows, rows - first));
  };
  const auto observe = [&] {
    if (!control.residuals)
      return;
    std::vector<float> rows(std::size_t{slots} * width);
    Check(hipStreamSynchronize(d.stream), "encoder");
    Check(hipMemcpy(rows.data(), x, rows.size() * sizeof(float),
                    hipMemcpyDeviceToHost),
          "readback");
    std::vector<float> patches(slot_of.size() * width);
    for (std::size_t p = 0; p < slot_of.size(); ++p)
      std::copy_n(rows.data() + slot_of[p] * width, width,
                  patches.data() + p * width);
    control.residuals(patches);
  };

  const std::uint32_t padded = PaddedColumns(c.PatchValues());
  passes(slots, [&](std::uint32_t first, std::uint32_t count) {
    Patchify(pixels.As<const std::uint8_t>(), raster + first, wide_half, count,
             geometry.width, c.patch_size, padded, d.stream);
    Multiply(d.patch.As<const std::uint16_t>(), wide_half, wide, count,
             c.hidden_size, padded, d.stream);
    Embed(wide, raster + first,
          taps_at.As<const PositionTap>() + std::size_t{first} * 4,
          d.positions.As<const float>(), d.norm_pre.gain.As<const float>(),
          d.norm_pre.bias.As<const float>(), c.norm_eps, x + first * width,
          count, c.hidden_size, d.stream);
  });
  observe();
  for (std::uint32_t l = 0; l < c.num_layers; ++l) {
    const Device::Layer& layer = d.layers[l];
    LayerNorm(x, layer.norm1.gain.As<const float>(),
              layer.norm1.bias.As<const float>(), c.norm_eps, half, slots,
              c.hidden_size, d.stream);
    passes(slots, [&](std::uint32_t first, std::uint32_t count) {
      Multiply(layer.qkv.As<const std::uint16_t>(), half + first * width, wide,
               count, 3 * c.hidden_size, c.hidden_size, d.stream);
      PlaceQkv(wide, layer.qkv_bias.As<const float>(), raster,
               turns_at.As<const float2>(), geometry.width, heads, first, count,
               c.num_heads, d.stream);
    });
    Attend(heads, raster,
           c.full[l] != 0 ? nullptr : windows_at.As<const uint2>(), half,
           c.num_heads, d.stream);
    passes(slots, [&](std::uint32_t first, std::uint32_t count) {
      MultiplyAdd(layer.o.As<const std::uint16_t>(),
                  layer.o_bias.As<const float>(), half + first * width,
                  x + first * width, count, c.hidden_size, c.hidden_size,
                  d.stream);
    });
    LayerNorm(x, layer.norm2.gain.As<const float>(),
              layer.norm2.bias.As<const float>(), c.norm_eps, half, slots,
              c.hidden_size, d.stream);
    passes(slots, [&](std::uint32_t first, std::uint32_t count) {
      MultiplyGelu(layer.up.As<const std::uint16_t>(),
                   layer.up_bias.As<const float>(), half + first * width,
                   wide_half, count, c.ffn_size, c.hidden_size, d.stream);
      MultiplyAdd(layer.down.As<const std::uint16_t>(),
                  layer.down_bias.As<const float>(), wide_half,
                  x + first * width, count, c.hidden_size, c.ffn_size,
                  d.stream);
    });
    observe();
    if (control.between && l + 1 < c.num_layers) {
      Check(hipStreamSynchronize(d.stream), "encoder");
      if (!control.between())
        return nullptr;
    }
  }

  LayerNorm(x, d.norm_post.gain.As<const float>(),
            d.norm_post.bias.As<const float>(), c.norm_eps, half, slots,
            c.hidden_size, d.stream);
  const std::uint32_t tokens =
      geometry.patches() / (c.merge_size * c.merge_size);
  std::unique_ptr<Embedding> out(new Embedding(tokens, c.output_size));
  passes(tokens, [&](std::uint32_t first, std::uint32_t count) {
    MergePatches(half, slots_at.As<const std::uint32_t>(), geometry.width,
                 c.merge_size, wide_half, first, count, c.hidden_size,
                 d.stream);
    // `wide` holds binary16 rows here: a product cannot write over its input.
    auto* const between = d.wide.As<std::uint16_t>();
    MultiplyGelu(d.adapter_in.As<const std::uint16_t>(), nullptr, wide_half,
                 between, count, c.adapter_size, c.MergedSize(), d.stream);
    MultiplyGelu(d.adapter_out.As<const std::uint16_t>(), nullptr, between,
                 wide_half, count, c.adapter_size, c.adapter_size, d.stream);
    Multiply(d.projection.As<const std::uint16_t>(), wide_half, wide, count,
             c.output_size, c.adapter_size, d.stream);
    RmsNorm(wide, c.output_eps, out->data_ + std::size_t{first} * c.output_size,
            count, c.output_size, d.stream);
  });
  Check(hipStreamSynchronize(d.stream), "encoder");
  return out;
}

}  // namespace gufo::models::muse_glimmer::vision
