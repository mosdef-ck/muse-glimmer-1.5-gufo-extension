// FP32 device operations of the Muse-Glimmer GGUF engine. Own work (MIT),
// except the K-quant products, which call the vendored Gufo kernels
// (third_party/gufo-qwen-kernels). Every kernel here works on one row (or
// one row and head) per work-group with a fixed reduction order, so a row's
// result does not depend on how many rows a launch holds (requirement G-inv,
// docs/HARDWARE.md). The operations follow llama.cpp b11719's CPU forms
// (docs/MODEL-CONTRACTS.md, "GGUF graph"): RMS sums of squares in double,
// mean and scale in FP32, sigmoid and SiLU as 1/(1+exp(-x)) and
// x/(1+exp(-x)), the soft-cap as scale, 1/cap, tanh, cap.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "muse_glimmer/gguf/gguf_config.hpp"
#include "muse_glimmer/gguf/hip/gguf_device_model.hpp"

namespace muse_glimmer::gguf_ops {

// out[r] = weightless RMS norm (eps) of the dequantized row ids[r] of
// `table` (rows of `width` values stored as `type`, `row_bytes` each).
void EmbedRows(QuantType type, const void* table, std::size_t row_bytes,
               const std::uint32_t* ids, float* out, std::size_t rows,
               std::size_t width, float eps, hipStream_t stream);

// The dequantized rows ids[0..rows) without any norm (the drafter's input,
// llama.cpp src/models/dflash.cpp:947).
void GatherRows(QuantType type, const void* table, std::size_t row_bytes,
                const std::uint32_t* ids, float* out, std::size_t rows,
                std::size_t width, hipStream_t stream);

// Gather the raw [anchor, mask, ..., mask] block without uploading IDs.
void GatherDraftRows(const GgufDeviceTensor& table, std::uint32_t anchor,
                     std::uint32_t mask, float* out, std::size_t rows,
                     hipStream_t stream);

// Phase 13B-1: the same gather with the anchor read from `d_anchor` (a
// device uint32) at run time, so a captured HIP graph stays valid as the
// anchor of the round advances. `mask` remains a launch-time constant.
void GatherDraftRowsFromPtr(const GgufDeviceTensor& table,
                            const std::uint32_t* d_anchor, std::uint32_t mask,
                            float* out, std::size_t rows, hipStream_t stream);

// Dequantized rows first..first+rows of a stored matrix (tests: K2).
void DequantizeRows(QuantType type, const void* matrix, std::size_t row_bytes,
                    std::size_t first, std::size_t rows, std::size_t width,
                    float* out, hipStream_t stream);

// out = (x * 1/sqrtf(mean(x^2) + eps)) * weight per row; weight may be null
// (weightless); out may alias in.
void RmsNorm(const float* in, const float* weight, float* out, std::size_t rows,
             std::size_t width, float eps, hipStream_t stream);

// residual += RMSNorm(branch) * weight. Retain the intermediate FP32
// rounding of the separate norm and add launches. When supplied, tap also
// receives the updated residual with tap_stride floats between rows.
void PostNormAdd(const float* branch, const float* weight, float* residual,
                 std::size_t rows, std::size_t width, float eps,
                 hipStream_t stream, float* tap = nullptr,
                 std::size_t tap_stride = 0);

// Phase 15B: residual += RMSNorm(branch) * post_weight together with the
// RMSNorm of the updated residual in one launch:
// normed = RMSNorm(residual) * next_weight (next_weight may be null for
// the weightless norm). The same BlockSumDouble trees, element order and
// FP32 roundings as the separate PostNormAdd + RmsNorm launches, bit for
// bit. When supplied, tap also receives the updated residual with
// tap_stride floats between rows.
void PostNormAddRmsNorm(const float* branch, const float* post_weight,
                        float* residual, const float* next_weight,
                        float* normed, std::size_t rows, std::size_t width,
                        float post_eps, float next_eps, hipStream_t stream,
                        float* tap = nullptr, std::size_t tap_stride = 0);

// Phase 13A: the residual add and the RMSNorm that follows it in one
// launch. r = residual[row][i] + delta[row][i] replaces the residual with
// the FP32 rounding AddKernel applies, the row double squares reduce
// through the BlockSumDouble tree RmsNormKernel uses, and
// normed[row][i] = (r * scale) * weight[i]. One block of kRowThreads
// threads per row; weight is never null.
void ResidualAddRmsNorm(float* residual, const float* delta,
                        const float* norm_weight, float* normed,
                        std::size_t rows, std::size_t width, float eps,
                        hipStream_t stream);

// The same per head of `dim` values, in place: values[row][head][dim] with
// `row_stride` floats between rows; weight [dim].
void HeadRmsNorm(float* values, const float* weight, std::size_t rows,
                 std::size_t heads, std::size_t dim, std::size_t row_stride,
                 float eps, hipStream_t stream);

// llama.cpp NORM RoPE (pairs of adjacent values) on q [rows][q_heads][dim]
// and k [rows][k_heads][dim], positions start..start+rows-1, FP32 tables
// [position][dim/2].
void RopeNorm(float* q, float* k, std::size_t rows, std::size_t q_heads,
              std::size_t k_heads, std::size_t dim, std::size_t start,
              const float* cosines, const float* sines, hipStream_t stream);

// Tiled FP16 keys interleave 8-channel groups across positions. A cache
// keeps one layout for its whole lifetime. Complete tiles keep the same
// allocation as row-major keys, including the drafter's extra block.
inline constexpr unsigned kTargetKeyTile = 64;
inline constexpr unsigned kDraftKeyTile = 16;

// Official target geometry, binary16 cache. Normalize Q and K, rotate
// both when tables are present and store the new K/V rows directly.
// `kv_capacity` > 0 stores position p at p % kv_capacity (the
// sliding-window ring, a multiple of the key tile); 0 is the linear
// layout of a global layer.
void PrepareHeads128(float* q, const float* k, const float* v,
                     const float* q_weight, const float* k_weight,
                     void* k_cache, void* v_cache, std::size_t rows,
                     std::size_t start, float eps, const float* cosines,
                     const float* sines, hipStream_t stream,
                     bool tiled_keys = false, std::size_t kv_capacity = 0);

// Phase 13B-2: the same prepare with the first position of the round read
// from `d_start` (a device size_t) inside the kernel, so one captured HIP
// graph serves every steady-state append round without node updates.
void PrepareHeads128FromPtr(float* q, const float* k, const float* v,
                            const float* q_weight, const float* k_weight,
                            __half* k_cache, __half* v_cache,
                            std::size_t rows, const std::size_t* d_start,
                            float eps, const float* cosines,
                            const float* sines, hipStream_t stream,
                            bool tiled_keys, std::size_t kv_capacity);

// Stores rows of k and v ([rows][width]) at positions start.. of the caches
// (binary16, round to nearest even, or FP32). `kv_capacity` > 0 wraps the
// position into the ring (p % kv_capacity); 0 is linear.
void WriteKv(const float* k, const float* v, void* k_cache, void* v_cache,
             std::size_t rows, std::size_t width, std::size_t start, bool fp32,
             hipStream_t stream, bool tiled_keys = false,
             std::size_t kv_capacity = 0);

// Phase 13B-1: the same write with the first position read from `d_start`
// (a device size_t) inside the kernel -- the element index is *d_start *
// width + i -- so one captured graph serves every round.
void WriteKvFromPtr(const float* k, const float* v, void* k_cache,
                    void* v_cache, std::size_t rows, std::size_t width,
                    const std::size_t* d_start, bool fp32, hipStream_t stream,
                    bool tiled_keys = false, std::size_t kv_capacity = 0);

// Reads tiled binary16 keys and ordinary values. A block end selects the
// eight-KV-head draft graph. Otherwise this is the two-KV-head target.
// `kv_capacity` > 0 reads the ring layout (position p at p % kv_capacity);
// 0 is linear.
// split_scratch (Phase 15A, default null) enables the exact split-K
// verification flash for rows 6..16 at start >= 255 with no block end and
// a window of 0 or at least 256: FlashPrefillAttention128SplitK +
// MergeGlobalSplits on kGraphRows * 32 * 32 * 130 floats of scratch.
// Phase 15C: with a block end (the DFlash draft), rows 6..16 take the
// same split-K over the eight-KV-head cache when split_scratch is set.
void TiledAttention128(const float* q, const void* keys, const void* values,
                       float* out, std::size_t rows, std::size_t start,
                       std::size_t window, float scale, hipStream_t stream,
                       std::optional<std::size_t> block_end = std::nullopt,
                       std::size_t kv_capacity = 0,
                       void* split_scratch = nullptr);

// Phase 13B-1: the eight-KV-head draft route of TiledAttention128
// (ParallelAttention128<4, true>) with the first position of the round
// read from `d_start` inside the kernel. `n_offset` is the last row of
// the draft block beyond that position -- constant per captured width,
// so the graph stays valid as the position advances. Phase 15C: rows
// 6..16 with `split_scratch` set (and a window of 0 or at least 256)
// take FlashPrefillAttention128SplitK<..., true> + MergeGlobalSplits
// instead -- the same scratch TiledAttention128 uses.
void TiledAttention128DraftFromPtr(const float* q, const void* keys,
                                   const void* values, float* out,
                                   std::size_t rows,
                                   const std::size_t* d_start,
                                   std::size_t n_offset, std::size_t window,
                                   float scale, hipStream_t stream,
                                   std::size_t kv_capacity = 0,
                                   void* split_scratch = nullptr);

// Phase 13B-2: the two-KV-head target route of TiledAttention128 with the
// first position read from `d_start` inside the kernel. Handles exactly the
// routes a captured append graph may take: rows <= 16, start >= 255, no
// block end, and a window of 0 or at least 256 (rows <= 2 take
// ParallelAttention128<8>, rows 3..5 ParallelAttention128<4>, rows 6..16
// FlashPrefillAttention128 -- the same kernels TiledAttention128 launches).
// split_scratch (Phase 15A, default null) switches rows 6..16 to
// FlashPrefillAttention128SplitK + MergeGlobalSplits, the same scratch
// TiledAttention128 uses.
void TiledAttention128TargetFromPtr(const float* q, const void* keys,
                                    const void* values, float* out,
                                    std::size_t rows,
                                    const std::size_t* d_start,
                                    std::size_t window, float scale,
                                    hipStream_t stream,
                                    std::size_t kv_capacity = 0,
                                    void* split_scratch = nullptr);

// Causal attention of q [rows][q_heads][dim] at positions start.. over the
// cache (keys FirstKey(p, window)..p), scores scaled by `scale`, FP32
// online softmax over fixed 64-key tiles, into out [rows][q_heads][dim].
// Query head h reads key/value head h / (q_heads / kv_heads).
void Attention(const float* q, const void* k_cache, const void* v_cache,
               float* out, std::size_t rows, std::size_t start,
               std::size_t q_heads, std::size_t kv_heads, std::size_t dim,
               std::size_t window, float scale, bool fp32, hipStream_t stream,
               std::size_t kv_capacity = 0);

// Fractional Q4 KV on global attention layers of the 1.5 target only.
// Fixed geometry: two KV heads of 128 and 32 query heads. key_bounds (when
// set) is the Phase 5 block-bound array of plan::kGlobalBlockBoundBytes
// bytes per plan::kGlobalBlockTokens keys; WriteGlobalKv then refreshes the
// bounds of every block its rows touch by unpacking the packed cache
// itself, so DFlash-2 rollbacks and truncations never leave stale bounds.
// `total_positions` (the exclusive end of the written range; start + rows
// when zero) caps the last refreshed block.
void WriteGlobalKv(const float* k, const float* v, void* keys, void* values,
                   std::size_t rows, std::size_t start, hipStream_t stream,
                   void* key_bounds = nullptr,
                   std::size_t total_positions = 0);

// Phase 13B-2: the same pack with the first position read from `d_start`
// (a device size_t) inside the kernels. With `key_bounds`, the bounds of
// every 64-key block the rows touch refresh through a fixed two-block
// launch (rows <= 16 <= kGlobalBlockTokens spans at most two blocks).
void WriteGlobalKvFromPtr(const float* k, const float* v, void* keys,
                          void* values, std::size_t rows,
                          const std::size_t* d_start, hipStream_t stream,
                          void* key_bounds = nullptr);
// sparse_scratch (with key_bounds) is the block-selection scratch of
// 5 * 32 * 52 unsigned words. Decode rounds of rows <= 5 at start >= 4096
// select, per row and query head, the sink blocks {0, 1}, the 16 tail
// blocks and the top-32 middle blocks by the exact interval upper bound,
// and attend those blocks only; every other route stays dense.
// split_scratch is the exact split-K scratch of
// kGraphRows * 32 * 32 * 130 floats: per (row, head, split) one partial
// (m, sum, acc[128]). Decode rounds of rows <= 5 at start >= 2048 (with
// no sparse route taken) run GqaGlobalAttention128 + MergeGlobalSplits:
// one workgroup per KV head serves all 16 query heads, so the Q4 cache
// travels 16x less from DRAM with zero approximation. Phase 15A:
// verification rounds of rows 6..16 at start >= 255 run
// FastGlobalFlashPrefillSplitK + MergeGlobalSplits on the same scratch.
// Null (the default) keeps the pre-Phase-6 routes.
void GlobalKvAttention(const float* q, const void* keys, const void* values,
                       float* out, std::size_t rows, std::size_t start,
                       float scale, hipStream_t stream,
                       void* key_bounds = nullptr,
                       unsigned* sparse_scratch = nullptr,
                       void* split_scratch = nullptr);

// Phase 13B-2: the same global attention with the first position read from
// `d_start` (a device size_t) inside the kernel. A captured graph replays
// every start >= 255: rows <= 5 run the exact 16:1 GQA split-K
// (GqaGlobalAttention128 + MergeGlobalSplits) when `split_scratch` is set
// (the engine always allocates it), else the parallel kernel; rows 6..16
// run FastGlobalFlashPrefillSplitK when `split_scratch` is set (Phase
// 15A), else FastGlobalFlashPrefill128. The bounds and the sparse
// selection stay host-decided and never enter the graph.
void GlobalKvAttentionFromPtr(const float* q, const void* keys,
                              const void* values, float* out, std::size_t rows,
                              const std::size_t* d_start, float scale,
                              hipStream_t stream, void* split_scratch);

// Shared paired FP16 path for 32 query heads of width 128. A block end
// selects the eight-KV-head DFlash graph, otherwise use the two-KV-head
// causal target. Return false for unaligned caches.
bool TryAttention128(const float* q, const void* k_cache, const void* v_cache,
                     float* out, std::size_t rows, std::size_t start,
                     std::size_t window, float scale, hipStream_t stream,
                     std::optional<std::size_t> block_end = std::nullopt,
                     std::size_t kv_capacity = 0);

// General geometry and FP32 cache fallback. The kernel test also runs
// this implementation on the 128-channel shape as a bitwise reference.
void AttentionGeneric(const float* q, const void* k_cache, const void* v_cache,
                      float* out, std::size_t rows, std::size_t start,
                      std::size_t q_heads, std::size_t kv_heads,
                      std::size_t dim, std::size_t window, float scale,
                      bool fp32, hipStream_t stream,
                      std::size_t kv_capacity = 0);

// Diagnostic only, never on a served path: the same attention with the
// arithmetic of llama.cpp's CPU flash attention on a binary16 cache (q
// rounded to binary16, keys one at a time, the value accumulator kept in
// binary16), to measure how much of the distance to the llama.cpp capture is
// that arithmetic (GgufEngineOptions::emulate_llama_cpu_attention).
// Binary16 caches only; dim a power of two up to 256.
void AttentionLlamaCpuF16(const float* q, const void* k_cache,
                          const void* v_cache, float* out, std::size_t rows,
                          std::size_t start, std::size_t q_heads,
                          std::size_t kv_heads, std::size_t dim,
                          std::size_t window, float scale, hipStream_t stream,
                          std::size_t kv_capacity = 0);

// values *= 1 / (1 + exp(-gate)).
void SigmoidMul(float* values, const float* gate, std::size_t count,
                hipStream_t stream);
// gate = gate / (1 + exp(-gate)) * up.
void SwiGlu(float* gate, const float* up, std::size_t count,
            hipStream_t stream);
// inout += other.
void Add(float* inout, const float* other, std::size_t count,
         hipStream_t stream);
// values = cap * tanh((values * scale) * (1 / cap)); cap 0: values * scale.
void Softcap(float* values, std::size_t count, float scale, float cap,
             hipStream_t stream);
// Row softmax in place: exp(x - max) * (1 / sum).
void SoftmaxRows(float* values, std::size_t rows, std::size_t width,
                 hipStream_t stream);
// Argmax over the first width columns per row, lowest index on ties.
void ArgmaxRows(const float* values, std::size_t rows, std::size_t stride,
                std::size_t width, std::int32_t* out, hipStream_t stream);

// Greedy verification. The inputs may be overwritten. With insufficient
// scratch this falls back to the separate Softcap and ArgmaxRows calls.
void SoftcapArgmaxRows(float* values, std::size_t rows, std::size_t stride,
                       std::size_t width, float scale, float cap, void* scratch,
                       std::size_t bytes, std::int32_t* ids,
                       hipStream_t stream);

// Four independent 1.5 compact projections (Q, gate, K, V) in one
// launch. Input and outputs have room for the entire padded width.
void ProjectAttention(const std::array<GgufDeviceTensor, 4>& weights,
                      const float* input, const std::array<float*, 4>& outputs,
                      std::size_t width, hipStream_t stream);

// Paired FFN projections and SiLU on compact 1.5 weights. Both input and
// output include all padding rows of the physical launch width. The
// input requires 16-byte alignment for vector loads.
void ProjectSwiGlu(const GgufDeviceTensor& gate, const GgufDeviceTensor& up,
                   const float* input, float* output, std::size_t width,
                   hipStream_t stream);

// Only after a complete uniform Q4_K scan. Rewrites a target layer
// matrix in place. The owner marks its layout compact after this call.
void RepackCompact(void* data, const GgufDeviceTensor& t, hipStream_t stream);

// y [rows][m] = x [rows][k] x w^T for a stored block matrix w [m][k], through
// the vendored sixteen-row kernel: `rows` must be a multiple of 16. With
// `grouped`, full 64-row spans run as one four-group launch; otherwise every
// group of sixteen is its own launch. Either way each row's bits are those of
// a single-group launch (checked bit for bit by muse_glimmer.gpu.q4_kernels
// for the grouped form).
void KQuantMatmul(QuantType type, const void* w, const float* x, float* y,
                  std::size_t m, std::size_t k, std::size_t rows, bool grouped,
                  hipStream_t stream, bool uniform_q4 = false,
                  GgufLayout layout = GgufLayout::kCanonical);

// ---- M4 (verify) ----
// Which launch a projection of `rows` real rows takes (plan muse-quant-2,
// section 1.2, below the fast prefill route): gguf_plan::LaunchWidth.
struct MatmulRoute {
  bool gemv = false;     // one row through the single-row GEMV (not Q8_0)
  bool narrow = false;   // widths 4 and 8, plus 5 and 9 for Q4_K
  bool grouped = false;  // full 64-row spans as one four-group launch
  bool uniform_q4 = false;  // 1.5 only, verified by the engine's load scan
  GgufLayout layout = GgufLayout::kCanonical;
};

// y [rows][m] = x [rows][k] x w^T through the launch MatmulRoute picks. x and
// y hold at least PaddedRows(rows) rows (the rows past `rows` up to the launch
// width are computed and ignored). With every field false but `grouped`, this
// is exactly the sixteen-row call above on PaddedRows(rows).
void KQuantMatmul(QuantType type, const void* w, const float* x, float* y,
                  std::size_t m, std::size_t k, std::size_t rows,
                  const MatmulRoute& route, hipStream_t stream);

// One launch of the vendored narrow kernel: `width` rows of x into
// `width` rows of y. Each row's bits are meant to equal the sixteen-row
// launch's (muse_glimmer.gpu.q4_kernels prints "narrow bits same").
void KQuantRows(QuantType type, const void* w, const float* x, float* y,
                std::size_t m, std::size_t k, std::size_t width,
                hipStream_t stream);
// ---- end M4 (verify) ----

// y [m] = w [m][k] x [k] through the vendored single-row GEMV (tests: the
// decode route Gufo uses beside the batch kernel).
void Gemv(QuantType type, const void* w, const float* x, float* y,
          std::size_t m, std::size_t k, hipStream_t stream);

// Diagnostic only, never on a served path: out = the FP32 values of `rows`
// rows of `width` (a multiple of 256) after a round trip through llama.cpp's
// Q8_K activation format (ggml quantize_row_q8_K_ref), which its CPU matmul
// applies before every K-quant dot product. Used to show how much of the
// distance to the llama.cpp CPU reference is that rounding
// (GgufEngineOptions::emulate_q8k_activations).
void Q8KRoundTrip(const float* in, float* out, std::size_t rows,
                  std::size_t width, hipStream_t stream);

}  // namespace muse_glimmer::gguf_ops
