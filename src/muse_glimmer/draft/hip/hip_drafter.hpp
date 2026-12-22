// The DFlash drafter of the quantized Muse-Glimmer release on a HIP device
// (gfx1151). Own work (MIT). HIP-free header: the runner seam and the tests
// include it from plain C++; the implementation is hip_drafter.hip.
//
// The original graph follows llama.cpp b11719 as documented in
// docs/MODEL-CONTRACTS.md ("DFlash drafter") and implemented on the CPU by
// draft/dflash_reference.cpp (test only). Structure read, not copied, from Gufo
// v0.41.0 src/models/qwen/hip/dflash.hpp and
// src/families/qwen/kernels/dflash_kernels.hip (a context pass that turns
// target features into per-layer K/V, a non-causal block pass over the
// windowed context, the target's head for the proposals).
//
// Muse Glimmer 1.5 adds DFlash-2 dynamic filters and a low-rank candidate
// selector. Their BF16 or Q8_0 weights stay on the device and use FP32
// accumulation.
// See docs/DFLASH2.md for the graph and verification instructions.
//
// The Q4_K / Q6_K / Q8_0 projections use the vendored Gufo K-quant kernel
// (third_party/gufo-qwen-kernels, via gguf_ops::KQuantMatmul) on whole groups
// of sixteen rows, or with narrow_rows at widths 4 and 8, plus 5 and 9
// for Q4_K. A row's result is independent of the number of rows in a call.
// Activations, norms and attention are FP32 with a fixed reduction order per
// row; the context K/V (and the block's own K/V during a Propose) are stored as
// binary16, llama.cpp's default cache type, or FP32 as a test option. No
// hipBLASLt.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "muse_glimmer/draft/dflash_files.hpp"
#include "muse_glimmer/draft/drafter.hpp"
#include "muse_glimmer/draft/hip/drafter_plan.hpp"
#include "muse_glimmer/gguf/gguf_plan.hpp"
#include "muse_glimmer/gguf/round_profile.hpp"

namespace muse_glimmer {

// Where the block's input rows come from.
enum class DraftEmbedding : std::uint8_t {
  // The target's token_embd row as stored, with no scale and no norm: what
  // llama.cpp's drafter reads (src/models/dflash.cpp:947). With a GgufEngine
  // host this is GgufEngine::RawEmbedRows; any other host is asked through
  // DraftHost::EmbedRows (the tiny test host returns raw rows).
  kRaw,
  // DraftHost::EmbedRows as the seam documents it: for a GgufEngine host, the
  // row after the target's weightless RMS norm (its layer-0 input). The
  // alternative to try if hardware check D2 shows low acceptance.
  kHostContract,
};

struct HipDrafterOptions {
  // Context positions the drafter's K/V holds: the target's context
  // (1..1048576). 0 means 8192.
  std::size_t context = 8192;
  // FP32 keys and values instead of binary16 (the tiny-model test against the
  // FP32 CPU reference runs both).
  bool kv_fp32 = false;
  DraftEmbedding embedding = DraftEmbedding::kRaw;
  // ---- M4 (verify) ----
  // Projections of the block pass (n + 1 rows) and of short context appends
  // at the vendored narrow widths (one row through the GEMV, widths 4 and
  // 8 for all formats, widths 5 and 9 for Q4_K). The same
  // switch as GgufEngineOptions::narrow_rows (gguf_plan::kNarrowRowsDefault);
  // with it off the drafter launches exactly what 0.3.0 launched.
  bool narrow_rows = gguf_plan::kNarrowRowsDefault;
  // Disable for replay against the original host tap path (tests).
  bool device_taps = true;
  // Phase 4: W4A8 dynamic INT8 activations on the drafter's own Q4_K
  // projections. The provider mirrors the target engine's option here when
  // the drafter is created (the engine's W4A8 choice is fixed before the
  // drafter exists); active only with the drafter's own verified uniform
  // Q4_K groups. Every matrix the W4A8 kernels accept is repacked in place
  // and marked; everything else keeps the KQuantMatmul route.
  bool w4a8 = false;
  // Phase 7: enable W4A8 on the drafter whenever its own scan verifies
  // uniform Q4_K groups, independently of the mirrored engine option -- a
  // mixed Q4_K_M target (Uncensored) leaves the engine's w4a8 false, yet
  // the drafter's groups may still verify uniform. Set false (with the
  // mirror off) to force the KQuantMatmul route on every drafter.
  bool w4a8_auto = true;
  // Stage times of drafted rounds (tests; the provider never sets it): the
  // block pass and the context appends, while profile->active().
  RoundProfile* profile = nullptr;
  // ---- end M4 (verify) ----
  // Load messages (the memory claim, timings). May be empty.
  std::function<void(std::string_view)> log;
};

struct HipDrafterReport {
  draft_plan::MemoryPlan claim;  // printed before any allocation
  std::uint64_t resident_weight_bytes = 0;
  double load_seconds = 0.0;
  std::size_t device_free_before = 0;
  std::size_t device_free_after = 0;
  std::size_t device_total = 0;
};

class HipDrafter final : public Drafter {
public:
  // Allocates every tensor, the K/V cache and scratch first (an out-of-memory
  // stops before any read), then uploads the tensors as stored. `files` is not
  // used after Open returns. Throws on any failure.
  static std::unique_ptr<HipDrafter> Open(const DflashFiles& files,
                                          const HipDrafterOptions& options);
  ~HipDrafter() override;
  HipDrafter(const HipDrafter&) = delete;
  HipDrafter& operator=(const HipDrafter&) = delete;

  void AppendContext(std::span<const float> tap_rows,
                     std::uint32_t first_position) override;
  DeviceTapBuffer BorrowTaps(Engine& engine, std::size_t rows) override;
  void AppendDeviceContext(std::size_t rows, std::uint32_t first) override;
  void Truncate(std::uint32_t n) override;
  bool SetConfidenceVerification(bool on, DraftHost& host) override;
  std::vector<TokenId> Propose(TokenId anchor, std::uint32_t position,
                               std::uint32_t n, DraftHost& host) override;
  std::size_t BlockSize() const override;

  std::size_t ContextLength() const;
  std::size_t ContextLimit() const;
  // Rows 1..n of the last Propose after output_norm, [n][hidden] FP32: what
  // the target's head read (the "hidden" of the tiny capture). DFlash-2
  // copies these rows to the host only when this diagnostic is requested.
  const std::vector<float>& LastHidden() const;
  const DflashConfig& config() const;
  const HipDrafterOptions& options() const;
  const HipDrafterReport& report() const;
  // Blocks until the device finished all queued work (timing).
  void Synchronize();
  // Switches HipDrafterOptions::narrow_rows between requests (tests).
  void SetNarrowRows(bool on);

private:
  struct Impl;
  explicit HipDrafter(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace muse_glimmer
