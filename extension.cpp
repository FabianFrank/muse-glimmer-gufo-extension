#include <gufo/ext/generated/muse_glimmer_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "probe.hpp"
#if defined(MUSE_GLIMMER_HIP)
#include "runner.hpp"
#endif

void muse_glimmer_register(gufo::ext::Registry& registry) {
  (void)registry;
}

void muse_glimmer_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_muse_glimmer::kProvider_muse_glimmer);
  registry.AddTextProvider({
      .id = "muse-glimmer",
      .probe = &gufo::models::muse_glimmer::ProbeMuseGlimmer,
      .probe_gguf = &gufo::models::muse_glimmer::ProbeMuseGlimmerGguf,
#if defined(MUSE_GLIMMER_HIP)
      .create = &gufo::models::muse_glimmer::CreateMuseGlimmerRunner,
#endif
      .speculative_defaults = {{.backend = "dflash2",
                                .max_draft_tokens = 15,
                                .min_draft_tokens = 1,
                                .draft_policy = "adaptive"}},
  });
}
