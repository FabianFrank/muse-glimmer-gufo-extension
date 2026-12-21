#include "hip/draft_model.hpp"

#include <cstring>
#include <exception>

#include "hip/arena.hpp"
#include "hip/draft_layers.hpp"

namespace gufo::models::muse_glimmer::rocm {
namespace {

/// Columns [part * cols, (part + 1) * cols) of `m`, owned.
struct Columns {
  Columns(const PackedMatrix& m, std::uint32_t part, std::uint32_t cols) {
    const auto copy = [&](const std::uint8_t* from, std::size_t stride,
                          std::size_t size) {
      std::vector<std::uint8_t> out(m.rows * size);
      for (std::size_t r = 0; r < m.rows; ++r)
        std::memcpy(&out[r * size], from + r * stride + part * size, size);
      return out;
    };
    const std::size_t all = std::size_t{2} * (m.cols / kGroupSize);
    const std::size_t some = std::size_t{2} * (cols / kGroupSize);
    codes = copy(m.codes, m.cols / 2, cols / 2);
    scale = copy(m.scale, all, some);
    offset = copy(m.offset, all, some);
    view = {.rows = m.rows,
            .cols = cols,
            .codes = codes.data(),
            .scale = scale.data(),
            .offset = offset.data()};
  }
  std::vector<std::uint8_t> codes, scale, offset;
  PackedMatrix view;
};

/// Columns [part * cols, (part + 1) * cols) of a GGUF matrix `m`, owned.
struct GgmlColumns {
  GgmlColumns(const GgmlMatrix& m, std::uint32_t part, std::uint32_t cols) {
    const std::size_t full_row = m.RowBytes();
    const std::size_t part_row = core::EncodedSizeBytes(m.type, cols);
    bytes.resize(std::size_t{m.rows} * part_row);
    for (std::size_t r = 0; r < m.rows; ++r) {
      std::memcpy(&bytes[r * part_row],
                  m.data + r * full_row + std::size_t{part} * part_row,
                  part_row);
    }
    view = {.rows = m.rows, .cols = cols, .type = m.type, .data = bytes.data()};
  }
  std::vector<std::uint8_t> bytes;
  GgmlMatrix view;
};

void Place(const DraftWeights& weights, const std::vector<Columns>& fuse,
           const std::vector<GgmlColumns>& gfuse, Arena& arena,
           DraftModel* out) {
  const DraftConfig& c = weights.config;
  const bool gguf = weights.IsGguf();
  const auto brain = [&](const std::uint8_t* data, std::size_t count) {
    return static_cast<const std::uint16_t*>(arena.Add(data, count * 2));
  };
  const std::size_t hidden = c.hidden_size;
  const auto grouped = [&](const std::uint8_t* data, std::size_t rows) {
    return static_cast<const std::uint16_t*>(arena.AddGrouped(
        data, rows, hidden / kBrainUnit, std::size_t{2} * kBrainUnit));
  };
  const auto conv = [&](const DraftConv& from) -> DeviceConv {
    const std::size_t parts = std::size_t{2} * kConvTaps;
    return {.base = brain(from.base, parts * hidden),
            .projection = grouped(from.projection, parts * c.ConvGroups())};
  };
  out->fuse.clear();
  out->gfuse.clear();
  if (gguf) {
    for (const GgmlColumns& part : gfuse)
      out->gfuse.push_back(arena.Add(part.view));
  } else {
    for (const Columns& part : fuse)
      out->fuse.push_back(arena.Add(part.view));
  }
  out->context_norm = arena.Add(weights.context_norm);
  out->output_norm = arena.Add(weights.output_norm);
  out->turns = arena.AddTurns(c.rope_theta);
  out->selector = grouped(weights.selector, c.rank);
  out->predecessor =
      brain(weights.predecessor, std::size_t{c.vocab_size} * c.rank);
  out->successor = brain(weights.successor, std::size_t{c.vocab_size} * c.rank);
  out->layers.clear();
  for (const DraftLayerWeights& w : weights.layers) {
    DraftLayer layer;
    if (gguf) {
      layer.gq = arena.Add(w.ggml.q);
      layer.gk = arena.Add(w.ggml.k);
      layer.gv = arena.Add(w.ggml.v);
      layer.go = arena.Add(w.ggml.o);
      layer.gffn_gate = arena.Add(w.ggml.ffn_gate);
      layer.gffn_up = arena.Add(w.ggml.ffn_up);
      layer.gffn_down = arena.Add(w.ggml.ffn_down);
    } else {
      layer.q = arena.Add(w.q);
      layer.k = arena.Add(w.k);
      layer.v = arena.Add(w.v);
      layer.o = arena.Add(w.o);
      layer.ffn_gate = arena.Add(w.ffn_gate);
      layer.ffn_up = arena.Add(w.ffn_up);
      layer.ffn_down = arena.Add(w.ffn_down);
    }
    layer.attn_conv = conv(w.attn_conv);
    layer.ffn_conv = conv(w.ffn_conv);
    layer.attn_norm = arena.Add(w.attn_norm);
    layer.ffn_norm = arena.Add(w.ffn_norm);
    layer.q_norm = arena.Add(w.q_norm);
    layer.k_norm = arena.Add(w.k_norm);
    out->layers.push_back(layer);
  }
}

}  // namespace

DraftModel::~DraftModel() {
  if (allocation_ != nullptr)
    (void)hipFree(allocation_);
}

std::unique_ptr<DraftModel> DraftModel::Upload(const DraftWeights& weights,
                                               std::string* error) {
  const DraftConfig& c = weights.config;
  const auto fail = [&](const std::string& what) {
    if (error != nullptr)
      *error = "muse_glimmer drafter: " + what;
    return nullptr;
  };
  if (c.head_dim != kHeadDim || c.num_heads != c.num_kv_heads * kDraftShare ||
      c.hidden_size > kMaxNormColumns || c.hidden_size % 512 != 0 ||
      c.ffn_size % 512 != 0 || c.conv_group != kConvGroup ||
      c.block_size != kDraftBlock || c.top_k != kCandidates)
    return fail("the GPU kernels do not support this shape");
  std::unique_ptr<DraftModel> model(new DraftModel);
  model->config = c;
  try {
    std::vector<Columns> fuse;
    std::vector<GgmlColumns> gfuse;
    if (weights.IsGguf()) {
      for (std::uint32_t i = 0; i < c.target_layers.size(); ++i)
        gfuse.emplace_back(weights.ggml_fuse, i, c.hidden_size);
    } else {
      for (std::uint32_t i = 0; i < c.target_layers.size(); ++i)
        fuse.emplace_back(weights.fuse, i, c.hidden_size);
    }
    // Columns' views point into their own vectors, which moves keep.
    Arena measure(nullptr);
    Place(weights, fuse, gfuse, measure, model.get());
    model->bytes = measure.size();
    if (hipMalloc(&model->allocation_, model->bytes) != hipSuccess) {
      model->allocation_ = nullptr;
      return fail("no device memory for " + std::to_string(model->bytes >> 20) +
                  " MiB of weights");
    }
    Arena arena(static_cast<std::uint8_t*>(model->allocation_));
    Place(weights, fuse, gfuse, arena, model.get());
  } catch (const std::exception& exception) {
    return fail(exception.what());
  }
  return model;
}

}  // namespace gufo::models::muse_glimmer::rocm
