// The Muse-Glimmer text engine for a K-quant GGUF on a HIP device (gfx1151).
// Own work (MIT). HIP-free header: the probe and the tests include it from
// plain C++; the implementation is gguf_engine_hip.hip.
//
// The graph is llama.cpp b11719's muse-glimmer graph (docs/MODEL-CONTRACTS.md,
// "GGUF graph"). Numerics: weights stay in their stored blocks and every
// projection runs through the vendored Gufo sixteen-row K-quant kernel on the
// packed blocks (FP32 activations and accumulation); the residual stream,
// norms, attention and elementwise steps are FP32; keys and values are
// stored as binary16 (llama.cpp's default cache type) or, as an option for
// the tiny-model gate, FP32.
//
// One arithmetic at every row count (requirement G-inv, docs/HARDWARE.md):
// each projection is launched on whole groups of sixteen rows, whatever the
// append size, and the kernel computes each row on its own; attention and
// norms are one work-group per row with a fixed reduction order that depends
// only on the row's position. Appending 1, 5 or 16 rows therefore gives the
// bits of single-token appends, and Truncate then re-Append gives the bits of
// a fresh run.
//
// Opt-in W4A8 replaces the 1.5 target's projection arithmetic, including
// the target head, while retaining row invariance. See docs/W4A8.md. Phase
// B: W4A8 pairs with the fast route -- a fast chunk dequantizes the
// W4A8-repacked tiles to BF16 (prefill_fast.hpp), the short appends and the
// head keep the W4A8 kernels.
//
// Fast prefill (GgufEngineOptions::prefill = kFast, off by default): appends
// of at least fast_min_rows rows read the prompt in chunks of up to
// fast_chunk_rows rows, each matrix dequantized once per chunk to BF16 and
// multiplied by hipBLASLt (prefill_fast.hpp). Those rows no longer carry the
// exact route's bits; shorter appends (decoding, drafted verification) and a
// short final remainder keep the exact route. docs/MODEL-CONTRACTS.md, "Fast
// prefill".
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "muse_glimmer/engine.hpp"
#include "muse_glimmer/gguf/draft_host.hpp"
#include "muse_glimmer/gguf/gguf_config.hpp"
#include "muse_glimmer/gguf/gguf_files.hpp"
#include "muse_glimmer/gguf/gguf_plan.hpp"
#include "muse_glimmer/gguf/gguf_profile.hpp"
#include "muse_glimmer/gguf/prefill_route.hpp"
#include "muse_glimmer/gguf/round_profile.hpp"

namespace muse_glimmer {

struct GgufDeviceTensor;

struct GgufEngineOptions {
  // Positions the K/V cache holds: 1..1048576, default 8192.
  std::size_t context = gguf_plan::kDefaultContext;
  // FP32 keys and values instead of binary16 (the tiny-model gate K1 runs
  // both; production uses binary16 as llama.cpp does).
  bool kv_fp32 = false;
  // Keep every row of the last Append for AllLogits (tests and the probe);
  // otherwise the last 64 rows are kept.
  bool keep_all_rows = false;
  // Full 64-row spans of a prefill chunk as one four-group launch instead of
  // four single-group launches (one pass over the weights instead of four).
  // On since muse_glimmer.gpu.q4_kernels showed on the device that both give
  // the same bits for every class of the UD-Q4_K_XL file ("grouped bits
  // same"); the parity rerun's dump is compared bit for bit with a run
  // without it (docs/HARDWARE.md, "Q4: decode route").
  bool grouped = true;
  // Single-row work (a one-token append, the one-row head of LastLogits)
  // through the vendored single-row GEMV instead of a padded sixteen-row
  // launch. muse_glimmer.gpu.q4_kernels showed on the device that the GEMV
  // gives the bits of the sixteen-row kernel for every (type, shape) class
  // of the UD-Q4_K_XL file ("GEMV bits same"), and gpu.q4_tiny checks G-inv
  // end to end with this route, so one-token appends keep the bits of
  // multi-row appends (docs/HARDWARE.md, "Q4: decode route").
  bool gemv_decode = true;
  // Diagnostic only, never set by the provider: round every projection's
  // FP32 input through llama.cpp's Q8_K activation format first
  // (gguf_ops::Q8KRoundTrip), to measure how much of the distance to the
  // llama.cpp CPU reference (gate Q-T5) comes from that rounding.
  bool emulate_q8k_activations = false;
  // Dynamic per-token INT8 activation quantization at target projections.
  // Requires the 1.5 uniform Q4_K layout. The engine leaves the draft
  // projections to the drafter, which mirrors this option at creation
  // (Phase 4, draft/hip/hip_drafter.hip).
  bool w4a8 = false;
  bool q4_kv = false;  // 1.5 global layers only
  // Diagnostic only, never set by the provider: attention with the
  // arithmetic of llama.cpp's CPU flash attention on a binary16 cache
  // (gguf_ops::AttentionLlamaCpuF16). Needs the binary16 cache.
  bool emulate_llama_cpu_attention = false;
  // ---- M4 (verify) ----
  // Projections through the vendored narrow kernels of widths 4 and 8,
  // plus widths 5 and 9 for Q4_K (gguf_plan::LaunchWidth). HeadArgmax
  // uses GEMV for one row. The device test muse_glimmer.gpu.q4_kernels
  // compares the bits to the sixteen-row launch for every matrix class.
  // With narrow_rows off, the engine uses the 0.3.0 launch widths.
  bool narrow_rows = gguf_plan::kNarrowRowsDefault;
  // Stage times of drafted rounds (tests and the probe; the provider never
  // sets it). The engine adds to it only while profile->active(), and then
  // synchronises its stream around each stage.
  RoundProfile* profile = nullptr;
  // ---- end M4 (verify) ----

  // How a prompt is read (prefill_route.hpp). kExact launches exactly what
  // release 0.3.0 launched. kFast: appends of at least fast_min_rows rows go
  // through the fast route in chunks of up to fast_chunk_rows rows (a
  // multiple of 64, at most 4096); its scratch is allocated and claimed only
  // then. The struct default stays kExact (the probe and the tests choose
  // per run); the GGUF provider passes kFast unless --muse-prefill exact.
  PrefillRoute prefill = PrefillRoute::kExact;
  std::size_t fast_min_rows = gguf_plan::kFastMinRows;
  std::size_t fast_chunk_rows = gguf_plan::kFastChunkRows;
  // Fast route only: take hipBLASLt's FP32 output where the device has it
  // (probed at creation). False (the default since Phase B) keeps the
  // BF16-output plans, widened to FP32 by a kernel: on gfx1151 the FP32-
  // output plans measured about eight times slower than the BF16-output ones
  // for the FFN products (docs/MODEL-CONTRACTS.md, "Fast prefill").
  bool fast_float_output = false;
  // Stage timers (gguf_profile.hpp): every stage boundary waits for the
  // stream. Never set by the provider; the probe's --profile.
  bool stage_timers = false;
  // Load messages (the memory claim, timings). May be empty.
  std::function<void(std::string_view)> log;
};

struct GgufLoadReport {
  gguf_plan::MemoryPlan claim;  // printed before any allocation
  std::uint64_t resident_weight_bytes = 0;
  double load_seconds = 0.0;           // weight upload
  std::size_t device_free_before = 0;  // hipMemGetInfo before allocation
  std::size_t device_free_after = 0;   // after weights, caches and scratch
  std::size_t device_total = 0;
  // Fast prefill only: "fp32" or "bf16-widened" (the product's output as
  // probed at creation; "" with the exact route) and the device bytes the
  // route allocated.
  std::string fast_output;
  std::uint64_t fast_allocated_bytes = 0;
};

class GgufEngine final : public Engine, public DraftHost {
public:
  static std::unique_ptr<GgufEngine> Open(const GgufFiles& files,
                                          const GgufEngineOptions& options);
  ~GgufEngine() override;
  GgufEngine(const GgufEngine&) = delete;
  GgufEngine& operator=(const GgufEngine&) = delete;

  void Reset() override;
  void Append(std::span<const std::int32_t> ids, const AppendOptions& options,
              TapOutput* taps) override;
  // After Truncate(n) with n < Length(), LastLogits stays available when
  // position n - 1 is among the kept rows of the last Append (a rejected
  // draft suffix); otherwise it throws std::logic_error until the next
  // Append. AllLogits throws until the next Append.
  void Truncate(std::size_t n) override;
  // Phase A: the sliding layers keep a ring of plan::SwaRingCapacity
  // positions; a rollback deeper than the ring's slack over the window
  // would leave stale keys inside a later query's window, so the engine
  // refuses it and the session replays from 0. A DFlash-2 block (1..16
  // rows) always fits the slack.
  bool CanTruncate(std::size_t n) const override;
  bool FastPrefillRows(std::size_t rows) const override;
  std::vector<float> LastLogits() override;
  std::vector<float> AllLogits() override;
  bool TryArgmaxRows(std::span<std::int32_t> predictions,
                     std::size_t valid_vocab) override;
  // Same final norm, head (including W4A8 if enabled), logit scale and
  // soft-cap as target logits. FP32 softmax, top k, lowest id on ties.
  std::vector<std::vector<TopEntry>> HeadReadout(std::span<const float> rows,
                                                 std::size_t count,
                                                 std::size_t k) override;
  std::size_t ContextLimit() const override;
  std::size_t Length() const override;

  // Diagnostic for the bisect of the distance to llama.cpp (tools/
  // bisect_layers.py, muse_glimmer_q4_probe --replay): decoder layer `layer`
  // alone on `input` (rows x hidden FP32, positions 0 to rows - 1), the
  // layer's output rows returned. Needs an empty engine (Length() == 0);
  // call Reset() before using the engine for anything else.
  std::vector<float> ReplayLayer(std::size_t layer,
                                 std::span<const float> input,
                                 std::size_t rows);

  // DraftHost (gguf/draft_host.hpp).
  std::vector<float> EmbedRows(std::span<const TokenId> ids) override;
  // Immutable output matrix shared with DFlash-2 on the same device.
  // The selector consumes unscaled logits, before the target's soft cap.
  const GgufDeviceTensor& DraftHead() const;
  // Canonical token embeddings, also read-only on the drafter stream.
  const GgufDeviceTensor& DraftEmbedding() const;
  // Covers the target matrices, including DraftHead(), not draft weights.
  bool HasUniformQ4() const;
  std::vector<TokenId> HeadArgmax(std::span<const float> normed_rows,
                                  std::size_t n_rows) override;
  // The dequantized token_embd rows without the weightless norm: what
  // llama.cpp's drafter reads (src/models/dflash.cpp:947, ggml_get_rows on
  // the shared table, no embedding scale in the drafter file). EmbedRows
  // above is the normed row (the DraftHost contract, the target's layer-0
  // input). The drafter decides which one it wants (hardware check D2).
  std::vector<float> RawEmbedRows(std::span<const TokenId> ids);

  const GgufTextConfig& config() const;
  const GgufEngineOptions& options() const;
  const GgufLoadReport& load_report() const;
  // Blocks until the device finished all queued work (timing).
  void Synchronize();
  // Switches GgufEngineOptions::narrow_rows between requests (tests compare
  // both routes on one loaded model).
  void SetNarrowRows(bool on);

  // Stage times since the last ResetProfile (or since Open); all zero unless
  // options().stage_timers. Waits for the device.
  GgufProfile Profile();
  void ResetProfile();

private:
  struct Impl;
  explicit GgufEngine(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace muse_glimmer
