#ifndef GUFO_MODELS_MUSE_GLIMMER_PROBE_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_PROBE_HPP_

#include <string_view>

namespace gufo::models::muse_glimmer {

/// `model_root` is a directory holding Muse Glimmer's packed INT4
/// safetensors. Reads only config.json.
[[nodiscard]] bool ProbeMuseGlimmer(std::string_view model_root);

}  // namespace gufo::models::muse_glimmer

#endif  // GUFO_MODELS_MUSE_GLIMMER_PROBE_HPP_
