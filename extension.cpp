#include <gufo/ext/generated/muse_glimmer_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "probe.hpp"

void muse_glimmer_register(gufo::ext::Registry& registry) {
  (void)registry;
}

// No runner yet: the probe recognizes the model, and Gufo reports that it
// cannot run it.
void muse_glimmer_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_muse_glimmer::kProvider_muse_glimmer);
  registry.AddTextProvider({
      .id = "muse-glimmer",
      .probe = &gufo::models::muse_glimmer::ProbeMuseGlimmer,
  });
}
