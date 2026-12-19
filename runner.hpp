#ifndef GUFO_MODELS_MUSE_GLIMMER_RUNNER_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_RUNNER_HPP_

#include <gufo/ext/text.hpp>
#include <memory>
#include <string>

namespace gufo::models::muse_glimmer {

/// Loads the INT4 directory `options.model_path`. Null with `*error` set when
/// it cannot.
[[nodiscard]] std::shared_ptr<ext::TextModelRunner> CreateMuseGlimmerRunner(
    const ext::TextRunnerOptions& options, std::string* error);

}  // namespace gufo::models::muse_glimmer

#endif  // GUFO_MODELS_MUSE_GLIMMER_RUNNER_HPP_
