#include "probe.hpp"

#include <filesystem>
#include <gufo/ext/gguf_reader.hpp>
#include <system_error>

#include "config.hpp"

namespace gufo::models::muse_glimmer {

bool ProbeMuseGlimmerGguf(const core::GgufReader& reader) {
  return reader.GetMetadataString("general.architecture") == "muse-glimmer";
}

bool ProbeMuseGlimmer(std::string_view model_root) {
  try {
    const std::filesystem::path path(model_root);
    std::error_code error;
    if (std::filesystem::is_regular_file(path, error)) {
      if (path.extension() != ".gguf")
        return false;
      const auto reader = core::GgufReader::OpenFile(path);
      return reader != nullptr && ProbeMuseGlimmerGguf(*reader);
    }
    return std::filesystem::is_regular_file(
               path / "model.safetensors.index.json", error) &&
           Config::FromDirectory(path, nullptr).has_value();
  } catch (...) {
    return false;
  }
}

}  // namespace gufo::models::muse_glimmer
