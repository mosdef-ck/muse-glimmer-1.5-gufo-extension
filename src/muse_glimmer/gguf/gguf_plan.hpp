// What the GGUF engine allocates on the device, and how an append is cut into
// chunks and kernel row groups. Own work (MIT). HIP-free; CPU-tested by
// muse_glimmer.gguf_files.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "muse_glimmer/gguf/gguf_config.hpp"

namespace muse_glimmer::gguf_plan {

// Rows of one forward chunk: four groups of sixteen, the most the vendored
// small-batch kernel takes in one launch.
inline constexpr std::size_t kChunkRows = 64;
// Rows of one full kernel group. Shorter launches use the same buffers.
inline constexpr std::size_t kGroupRows = 16;
// Rows of one head batch (logits, read-outs, HeadArgmax).
inline constexpr std::size_t kHeadRows = 16;
// Residual rows of the last append kept for logits (all rows when the engine
// keeps every row).
inline constexpr std::size_t kKeepRows = 64;
// Keys per attention tile (fixed: the reduction order of a row depends only
// on its position and the window).
inline constexpr std::size_t kAttentionTile = 64;

// The 1.5 target has two 128-channel KV heads. A group of 32 packed
// channels uses two binary16 parameters and 16 bytes of nibbles.
inline constexpr std::size_t kKvGroupBytes = 20;
inline constexpr std::size_t kGlobalKvRowBytes = 2 * 128 / 32 * kKvGroupBytes;
inline constexpr std::size_t kMixedKvBytesPerToken =
    2 * (13 * kGlobalKvRowBytes + 39 * 2 * 128 * sizeof(std::uint16_t));

// Phase 5 (exact-upper-bound block-sparse attention): the 13 NoPE global Q4
// KV layers keep, per block of kGlobalBlockTokens (= kAttentionTile, 64)
// keys, the exact per-dimension minimum and maximum of their keys:
// 2 KV heads * 128 dims * 2 bounds * sizeof(binary16) = 1024 bytes per
// block (~16 MB per layer at the 1M context, ~218 MB over all 13). Long-
// context decode (rows <= 5 at start >= 4096) scores every middle block
// with scale * sum_d max(q[d] * k_min[d], q[d] * k_max[d]) -- an upper
// bound of every q.k dot the block holds -- and attends the sink blocks
// {0, 1}, the 16 tail blocks and the top-32 middle blocks only.
// PlanMemory counts the bounds into kv_cache when q4_kv is set (about
// 218 MB over the 13 layers at the 1M context); the engine allocates
// them next to the caches.
inline constexpr std::size_t kGlobalBlockTokens = 64;
inline constexpr std::size_t kGlobalBlockBoundBytes =
    2 * 128 * 2 * sizeof(std::uint16_t);
static_assert(kGlobalBlockTokens == kAttentionTile);
static_assert(kGlobalBlockBoundBytes == 1024);

// The number of kGlobalBlockTokens-sized blocks `context` positions span.
inline constexpr std::size_t GlobalBlockCount(std::size_t context) {
  return (context + kGlobalBlockTokens - 1) / kGlobalBlockTokens;
}

inline constexpr std::size_t kDefaultContext = 8192;
// The native 1M context of the 1.5 GGUF target (1,048,576 positions) and of
// its DFlash-2 drafter. The BF16 safetensors engine keeps its own smaller
// ceiling (hip/upload_plan.hpp kMaxContext, 32768).
inline constexpr std::size_t kMaxContext = 1048576;

// Fast prefill (PrefillRoute::kFast, docs/MODEL-CONTRACTS.md "Fast
// prefill"): appends of at least kFastMinRows rows are cut into chunks of up
// to kFastChunkRows rows; per chunk every matrix is dequantized once to BF16.
// A remainder shorter than kFastMinRows keeps the exact route. The probe can
// try other chunk sizes up to kFastMaxChunkRows.
inline constexpr std::size_t kFastMinRows = 96;
inline constexpr std::size_t kFastChunkRows = 1024;
inline constexpr std::size_t kFastMaxChunkRows = 4096;
// The workspace native::Blas allocates (hip/native_ops.hip,
// Blas::Impl::kWorkspaceBytes); the fast route checks it at engine creation.
inline constexpr std::uint64_t kFastBlasWorkspaceBytes = 80ULL << 20;

// rows rounded up to whole kernel groups.
constexpr std::size_t PaddedRows(std::size_t rows) {
  return (rows + kGroupRows - 1) / kGroupRows * kGroupRows;
}

// ---- M4 (verify): row-proportional projections ----
// Default of GgufEngineOptions::narrow_rows and HipDrafterOptions::narrow_rows
// (one switch for the target, the drafter and both heads). On since 0.4.0, by
// the rule of plan muse-quant-2, section 1.1: muse_glimmer.gpu.q4_kernels
// printed "narrow bits same" for every class of the three files, the tiny
// G-inv narrow lines were bit-identical and D1 passed with it on the device
// (docs/QUALITY.md, release 0.4.0).
inline constexpr bool kNarrowRowsDefault = true;

// The rows one launch of a projection computes for `rows` real rows (plan
// muse-quant-2, section 1.2, steps 2 to 4): 1 for a single row through the
// GEMV (`gemv`); with `narrow`, 4 for 2 to 4 rows and 8 for 5 to 8 rows (and
// for a single row when `gemv` is off); otherwise whole groups of sixteen.
// Q4_K also has exact launches for the anchor plus four or eight proposals.
// With `narrow` off this is the 0.3.0 route exactly.
constexpr std::size_t LaunchWidth(std::size_t rows, bool gemv, bool narrow,
                                  QuantType type) {
  if (gemv && rows == 1)
    return 1;
  if (narrow && rows <= 4)
    return 4;
  if (narrow && type == QuantType::kQ4_K && (rows == 5 || rows == 9))
    return rows;
  if (narrow && rows <= 8)
    return 8;
  return kGroupRows;
}
// ---- end M4 (verify) ----

struct Chunk {
  std::size_t begin = 0;  // index into the appended ids
  std::size_t rows = 0;
  std::size_t start = 0;  // absolute position of the first row
  bool fast = false;      // projections through the fast route
};

// Splits an append of `count` ids at position `length` into chunks of at
// most kChunkRows rows. Throws std::length_error past `context`.
std::vector<Chunk> SplitAppend(std::size_t length, std::size_t count,
                               std::size_t context);

// The fast route's split: an append of fewer than `min_rows` ids is
// SplitAppend's; otherwise fast chunks of up to `chunk_rows` rows while at
// least `min_rows` ids remain, then the remainder in exact chunks of at most
// kChunkRows rows. Throws std::length_error past `context` and
// std::invalid_argument unless 1 <= min_rows <= chunk_rows <=
// kFastMaxChunkRows.
std::vector<Chunk> SplitFastAppend(std::size_t length, std::size_t count,
                                   std::size_t context, std::size_t chunk_rows,
                                   std::size_t min_rows);

// The first key a query at `position` sees: position - window + 1 on a
// sliding layer (llama.cpp masks keys with position - key >= window,
// llama-hparams.h is_masked_swa), 0 on a full layer (window 0).
constexpr std::size_t FirstKey(std::size_t position, std::size_t window) {
  return window && position + 1 > window ? position + 1 - window : 0;
}

// Sliding-window ring buffer: the 39 sliding layers keep only a ring of
// their window plus kSwaRingSlack positions, rounded up to whole attention
// tiles so a tile of 64 keys never wraps mid-tile, and never more positions
// than the context. A query at position p reads the keys
// FirstKey(p, window)..p (at most `window` of them), and the slack keeps
// those slots ahead of the next overwrite. Global layers (window 0) keep the
// whole context.
inline constexpr std::size_t kSwaRingSlack = 2048;

inline constexpr std::size_t SwaRingCapacity(std::size_t context,
                                             std::size_t window) {
  if (!window)
    return context;
  const std::size_t cap =
      ((window + kSwaRingSlack + kAttentionTile - 1) / kAttentionTile) *
      kAttentionTile;
  return std::min(context, cap);
}

struct MemoryPlan {
  std::uint64_t weights = 0;
  std::uint64_t kv_cache = 0;      // keys and values, every layer
  std::uint64_t rope_tables = 0;   // FP32 cos and sin for every position
  std::uint64_t activations = 0;   // one chunk of every intermediate
  std::uint64_t head = 0;          // head input and output batches
  std::uint64_t kept_rows = 0;     // residual rows kept for logits
  std::uint64_t fast_prefill = 0;  // FastPrefillPlan::Total(); 0 when exact
  std::uint64_t Total() const {
    return weights + kv_cache + rope_tables + activations + head + kept_rows +
           fast_prefill;
  }
};

MemoryPlan PlanMemory(const GgufTextConfig& config, std::uint64_t weight_bytes,
                      std::size_t context, bool kv_fp32, bool keep_all_rows,
                      bool q4_kv = false);
std::string DescribeMemory(const MemoryPlan& plan, std::size_t context,
                           bool kv_fp32, bool q4_kv = false);

// Bytes of one chunk of every intermediate at `rows` rows (PlanMemory's
// activations at kChunkRows).
std::uint64_t ChunkActivationBytes(const GgufTextConfig& config,
                                   std::size_t rows);

// What the fast route adds to the claim (allocated only when it is on).
struct FastPrefillPlan {
  std::size_t chunk_rows = 0;
  std::uint64_t weight_scratch = 0;  // the largest projection matrix, BF16
  std::uint64_t input_bf16 = 0;      // chunk rows x the widest input, BF16
  // chunk rows x the widest output, BF16: allocated only when hipBLASLt has
  // no BF16-in FP32-out product on the device (the claim counts it anyway).
  std::uint64_t output_bf16 = 0;
  std::uint64_t activations = 0;     // chunk intermediates beyond kChunkRows
  std::uint64_t blas_workspace = 0;  // kFastBlasWorkspaceBytes
  std::uint64_t Total() const {
    return weight_scratch + input_bf16 + output_bf16 + activations +
           blas_workspace;
  }
};

// Throws std::invalid_argument unless chunk_rows is a multiple of kChunkRows
// no larger than kFastMaxChunkRows (the fast route pads a chunk's rows to a
// multiple of 64 inside the chunk buffers).
FastPrefillPlan PlanFastPrefill(const GgufTextConfig& config,
                                std::size_t chunk_rows);
std::string DescribeFastPrefill(const FastPrefillPlan& plan);

// FP32 RoPE tables in the shape of llama.cpp's CPU backend (ggml-cpu ops.cpp
// ggml_rope_cache_init with ext_factor 0, freq_scale 1, attention factor 1):
// theta_scale = pow(base, -2/dim); theta starts at the position and is
// multiplied by theta_scale once per pair. The angle is carried in double and
// only the stored cos and sin are FP32: near the 1048576 maximum an FP32 theta
// has an ULP above 0.03, which would smear the angle through the recurrence.
// Row p holds dim/2 values for position p.
void RopeTables(float base, std::size_t dim, std::size_t positions,
                std::vector<float>& cosines, std::vector<float>& sines);

}  // namespace muse_glimmer::gguf_plan
