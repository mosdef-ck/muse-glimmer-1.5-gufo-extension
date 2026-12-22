// The seam between the quantized (GGUF) text engine and the rest of the
// extension: the engine factory the runner calls and the DraftHost interface
// the drafter uses. Own work (MIT). HIP-free, so the runner, the drafter and
// the CPU reference compile against it without the device code.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "muse_glimmer/engine.hpp"
#include "muse_glimmer/gguf/draft_host.hpp"
#include "muse_glimmer/gguf/prefill_route.hpp"

namespace muse_glimmer {

struct GgufPrecision {
  bool w4a8 = false;
  bool q4_kv = false;  // 1.5 global layers only
  // How the engine reads prompts (prefill_route.hpp). Phase B: the GGUF
  // provider defaults to the fast route (--muse-prefill), so a long-context
  // prefill reads through the BF16 hipBLASLt products on its own;
  // --muse-prefill exact keeps the exact route.
  PrefillRoute prefill = PrefillRoute::kFast;
};

struct GgufFiles;  // gguf_files.hpp

// DraftHost and TokenId: gguf/draft_host.hpp (shared with the CPU reference).

// The text engine on the device (HIP, gfx1151) for a validated main GGUF
// (OpenGgufFiles), with a K/V cache of `context` positions (0 = the default
// 8192; at most 1048576). The returned engine also implements DraftHost
// (AsDraftHost below). Returns null and sets `error` (when non-null) on any
// failure; never throws. Defined only in the HIP target
// (gguf/hip/gguf_engine_hip.hip); MUSE_GLIMMER_HAVE_GGUF_ENGINE is defined
// where it links.
std::unique_ptr<Engine> CreateGgufEngine(const GgufFiles& files,
                                         std::uint32_t context,
                                         std::string* error);

// The same with an explicit prompt-reading route; kExact is the call above.
// With kFast, `*fast_bytes` (when non-null) receives the device bytes the
// fast route adds to the engine's claim (gguf_plan FastPrefillPlan::Total();
// 0 with kExact). `precision` carries the W4A8, Q4-KV and prefill choices;
// the explicit `prefill` argument wins over `precision.prefill`.
std::unique_ptr<Engine> CreateGgufEngine(const GgufFiles& files,
                                         std::uint32_t context,
                                         PrefillRoute prefill,
                                         std::string* error,
                                         std::uint64_t* fast_bytes = nullptr,
                                         GgufPrecision precision = {});

// The DraftHost side of an engine CreateGgufEngine returned (null for an
// engine that is not a DraftHost).
inline DraftHost* AsDraftHost(Engine* engine) {
  return dynamic_cast<DraftHost*>(engine);
}

}  // namespace muse_glimmer
