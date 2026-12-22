#ifndef GUFO_MODELS_MUSE_GLIMMER_TENSOR_FILES_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_TENSOR_FILES_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <gufo/ext/platform/mapped_file.hpp>
#include <gufo/ext/safetensors.hpp>
#include <initializer_list>
#include <string>
#include <unordered_map>
#include <vector>

#include "weights.hpp"

namespace gufo::models::muse_glimmer {

/// The tensors of a directory with a `model.safetensors.index.json`. Every
/// getter throws std::runtime_error when the tensor is absent or differs in
/// type or shape.
class TensorFiles {
public:
  /// The mapped files go to `shards`, which the views point into.
  TensorFiles(const std::filesystem::path& directory,
              std::vector<platform::ReadOnlyMappedFile>* shards);

  [[nodiscard]] const std::uint8_t* Get(
      const std::string& name, safetensors::Dtype dtype,
      std::initializer_list<std::uint64_t> shape) const;
  /// `name`.weight_packed, .weight_scale and .weight_offset. Throws when a
  /// scale or an offset is infinite or NaN.
  [[nodiscard]] PackedMatrix Packed(const std::string& name, std::uint32_t rows,
                                    std::uint32_t cols) const;
  /// The bfloat16 vector `name`.weight, plus `shift`.
  [[nodiscard]] std::vector<float> Norm(const std::string& name,
                                        std::uint32_t size, float shift) const;

private:
  struct Entry {
    const std::uint8_t* data;
    safetensors::Dtype dtype;
    std::vector<std::uint64_t> shape;
  };
  std::unordered_map<std::string, Entry> entries_;
};

/// Lets go of file pages that were copied to the GPU. Windows counts every page
/// read from a mapped file as in use until memory runs out, so a load would
/// need room for the weights twice. It keeps the contents of any page. Does
/// nothing on Linux, where the same call would drop those of memory that no
/// file backs.
void ReleaseCopied(const void* data, std::size_t bytes) noexcept;

}  // namespace gufo::models::muse_glimmer

#endif  // GUFO_MODELS_MUSE_GLIMMER_TENSOR_FILES_HPP_
