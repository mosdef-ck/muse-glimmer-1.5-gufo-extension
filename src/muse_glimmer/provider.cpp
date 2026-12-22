// Registration entry points. Own work (MIT); structure follows
// mecattaf/hy-memory-gufo-extension 8f420cae (Apache-2.0, same author).
#include <gufo/ext/registry.hpp>

#if defined(MUSE_GLIMMER_PROVIDER_RUNTIME)
#include <gufo/ext/generated/muse_legacy_constants.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/text.hpp>

#include "config.hpp"
#include "gguf/components.hpp"
#include "gguf/draft_options.hpp"
#include "runner.hpp"
#include "tool_dialect.hpp"

namespace {
bool ProbeGgufFile(const gufo::core::GgufReader& reader) {
  return muse_glimmer::gguf::IsMainArchitecture(
      reader.GetMetadataString("general.architecture").value_or(""));
}
}  // namespace

void muse_legacy_provider_register(gufo::ext::Registry& registry) {
  muse_glimmer::RegisterMuseGlimmerToolDialect();
  registry.AddProvider(
      gufo::ext::generated::extension_muse_legacy::kProvider_muse_legacy);
  registry.AddTextProvider({
      .id = "muse_legacy",
      .probe = &muse_glimmer::ProbeModel,
      .create = &muse_glimmer::CreateRunner,
  });
}

// The quantized model (release 0.3.0): its own entry, as every provider has
// one; HIP only, like the other providers.
void muse_legacy_gguf_provider_register(gufo::ext::Registry& registry) {
  muse_glimmer::RegisterMuseGlimmerToolDialect();
  registry.AddProvider(gufo::ext::generated::extension_muse_legacy::
                           kProvider_muse_legacy_gguf);
  registry.AddTextProvider({
      .id = "muse_legacy_gguf",
      .probe = &muse_glimmer::gguf::ProbeDirectory,
      .probe_gguf = &ProbeGgufFile,
      .create = &muse_glimmer::CreateGgufRunner,
      // The host's dflash2 backend carries the drafter: this model has no
      // other (docs/RUNNER.md, "Host contract"). Four tokens a round is the
      // prose setting; --muse-draft-max overrides it up to 15.
      .speculative_defaults = {{.backend = "dflash2",
                                .max_draft_tokens =
                                    muse_glimmer::gguf::kHostDefaultDraftTokens,
                                .min_draft_tokens =
                                    muse_glimmer::gguf::kHostMinDraftTokens,
                                .draft_policy = {},
                                .draft_policies = {}}},
  });
}
#else
void muse_legacy_register(gufo::ext::Registry&) {}
#endif
