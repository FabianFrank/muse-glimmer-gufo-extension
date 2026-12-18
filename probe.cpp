#include "probe.hpp"

#include <filesystem>
#include <system_error>

#include "config.hpp"

namespace gufo::models::muse_glimmer {

bool ProbeMuseGlimmer(std::string_view model_root) {
  try {
    const std::filesystem::path path(model_root);
    std::error_code error;
    return std::filesystem::is_regular_file(
               path / "model.safetensors.index.json", error) &&
           Config::FromDirectory(path, nullptr).has_value();
  } catch (...) {
    return false;
  }
}

}  // namespace gufo::models::muse_glimmer
