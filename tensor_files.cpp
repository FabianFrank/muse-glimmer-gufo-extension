#include "tensor_files.hpp"

#include <bit>
#include <cstring>
#include <exception>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <gufo/ext/platform/prefault.hpp>
#include <gufo/ext/safetensors.hpp>
#include <initializer_list>
#include <iterator>
#include <map>
#include <span>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace gufo::models::muse_glimmer {

using safetensors::Dtype;

TensorFiles::TensorFiles(const std::filesystem::path& directory,
                         std::vector<platform::ReadOnlyMappedFile>* shards) {
  const auto index_path = directory / "model.safetensors.index.json";
  std::ifstream file(index_path, std::ios::binary);
  if (!file)
    throw std::runtime_error("cannot read " + index_path.string());
  const std::string text{std::istreambuf_iterator<char>(file), {}};
  const json::Value index = json::parse(text);
  const json::Value* map = index.find("weight_map");
  if (map == nullptr || !map->is_object())
    throw std::runtime_error(index_path.string() + ": no weight_map");

  std::map<std::string, std::size_t> names;  // shard -> tensors expected
  for (const auto& [tensor, shard] : map->members())
    ++names[shard.str()];
  for (const auto& [name, expected] : names) {
    // A shard is a file of this directory, never a path out of it.
    if (name.empty() || std::filesystem::path(name).filename() != name)
      throw std::runtime_error("invalid shard name \"" + name + "\"");
    std::string error;
    auto mapped = platform::ReadOnlyMappedFile::Open(directory / name, &error);
    if (!mapped.valid())
      throw std::runtime_error(name + ": " + error);
    const auto header = safetensors::Parse(
        std::as_bytes(std::span(mapped.data(), mapped.size())));
    for (const auto& tensor : header.tensors) {
      const json::Value* owner = map->find(tensor.name);
      if (owner == nullptr || owner->str() != name)
        throw std::runtime_error(name + ": " + tensor.name +
                                 " does not match the index");
      entries_.emplace(
          tensor.name,
          Entry{mapped.data() + header.payload_offset + tensor.begin,
                tensor.dtype, tensor.shape});
    }
    if (header.tensors.size() != expected)
      throw std::runtime_error(name + ": tensors of the index are missing");
    shards->push_back(std::move(mapped));
  }
}

const std::uint8_t* TensorFiles::Get(
    const std::string& name, Dtype dtype,
    std::initializer_list<std::uint64_t> shape) const {
  const auto found = entries_.find(name);
  if (found == entries_.end())
    throw std::runtime_error("missing tensor " + name);
  const Entry& entry = found->second;
  if (entry.dtype != dtype || entry.shape != std::vector(shape))
    throw std::runtime_error("tensor " + name +
                             " has an unexpected type or shape");
  return entry.data;
}

namespace {

/// Throws when one of `count` binary16 values is infinite or NaN: its exponent
/// bits are all ones.
void RequireFinite(const std::string& name, const std::uint8_t* halves,
                   std::size_t count) {
  constexpr std::uint16_t kExponent = 0x7C00;
  unsigned bad = 0;
  for (std::size_t i = 0; i < count; ++i) {
    std::uint16_t bits;
    std::memcpy(&bits, halves + 2 * i, 2);
    bad |= (bits & kExponent) == kExponent ? 1U : 0U;
  }
  if (bad != 0)
    throw std::runtime_error("tensor " + name + " has a non-finite value");
}

}  // namespace

PackedMatrix TensorFiles::Packed(const std::string& name, std::uint32_t rows,
                                 std::uint32_t cols) const {
  const std::uint64_t groups = cols / kGroupSize;
  PackedMatrix matrix{
      .rows = rows,
      .cols = cols,
      .codes = Get(name + ".weight_packed", Dtype::kU8, {rows, cols / 2}),
      .scale = Get(name + ".weight_scale", Dtype::kF16, {rows, groups}),
      .offset = Get(name + ".weight_offset", Dtype::kF16, {rows, groups})};
  // A damaged scale or offset would otherwise surface as NaN logits.
  RequireFinite(name + ".weight_scale", matrix.scale, rows * groups);
  RequireFinite(name + ".weight_offset", matrix.offset, rows * groups);
  return matrix;
}

std::vector<float> TensorFiles::Norm(const std::string& name,
                                     std::uint32_t size, float shift) const {
  const std::uint8_t* data = Get(name + ".weight", Dtype::kBF16, {size});
  std::vector<float> out(size);
  for (std::uint32_t i = 0; i < size; ++i) {
    std::uint16_t bits;
    std::memcpy(&bits, data + 2 * std::size_t{i}, 2);
    out[i] = std::bit_cast<float>(std::uint32_t{bits} << 16U) + shift;
  }
  return out;
}

void ReleaseCopied([[maybe_unused]] const void* data,
                   [[maybe_unused]] std::size_t bytes) noexcept {
#if defined(_WIN32)
  platform::ReleaseMappedPages(data, bytes);
#endif
}

}  // namespace gufo::models::muse_glimmer
