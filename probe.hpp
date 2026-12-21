#ifndef GUFO_MODELS_MUSE_GLIMMER_PROBE_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_PROBE_HPP_

#include <string_view>

namespace gufo::core {
class GgufReader;
}

namespace gufo::models::muse_glimmer {

/// `model_root` is either a directory holding Muse Glimmer's packed INT4
/// safetensors or a GGUF file whose architecture is `muse-glimmer`.
[[nodiscard]] bool ProbeMuseGlimmer(std::string_view model_root);

/// True when `reader` holds a `muse-glimmer` GGUF model.
[[nodiscard]] bool ProbeMuseGlimmerGguf(const core::GgufReader& reader);

}  // namespace gufo::models::muse_glimmer

#endif  // GUFO_MODELS_MUSE_GLIMMER_PROBE_HPP_
