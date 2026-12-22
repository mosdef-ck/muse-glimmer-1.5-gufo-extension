// The fast prompt-reading route of the GGUF engine (PrefillRoute::kFast).
// Own work (MIT). docs/MODEL-CONTRACTS.md, "Fast prefill".
//
// Per prefill chunk (up to 1,024 rows), each packed projection matrix is
// dequantized once into a BF16 scratch the size of the largest matrix
// (DequantToBf16: one launch per matrix, the vendored block decode -- or the
// W4A8 tile decode of w4a8.hip for a W4A8-repacked matrix, Phase B -- round
// to nearest even), the chunk's FP32 input rows are rounded to BF16, and the
// product runs through this repository's hipBLASLt route (native::Blas, the
// 0.1.0 BF16 engine's) with FP32 accumulation and, where the device offers
// it, FP32 output; otherwise BF16 output widened to FP32. Everything else of
// the layer (norms, RoPE, K/V writes, attention, taps) is the exact route's.
// The design follows Gufo v0.41.0's own BF16 prefill GEMM idea
// (src/families/qwen/kernels/prefill_gemm.hip LaunchDequantizeToBf16 with
// hipblaslt_gemm.hip RunBf16); no code is taken from it.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <set>
#include <string_view>
#include <tuple>

#include "muse_glimmer/gguf/gguf_config.hpp"
#include "muse_glimmer/gguf/gguf_plan.hpp"
#include "muse_glimmer/gguf/gguf_profile.hpp"
#include "muse_glimmer/gguf/hip/gguf_device_model.hpp"
#include "muse_glimmer/hip/native_ops.hpp"

namespace muse_glimmer::prefill_fast {

// out [m][k] BF16 = the stored matrix (m rows of k values, `row_bytes` per
// stored row; a block format or F32) dequantized and rounded to BF16, nearest
// even (prefill_fast_decode.hpp DecodeSixteenBf16). One launch. `layout`
// selects the stored form: the canonical blocks, or GgufLayout::kW4A8, whose
// tiles (w4a8.hip: [group][slice][channel] packets of sixteen bytes,
// [group][channel] float2 scale/min factors) hold the same Q4_K values as
// scale * q - min and dequantize through DequantW4A8ToBf16Kernel.
// GgufLayout::kW4A8Mixed and kCoalescedQ4K (Phase 9 and 9B) carry the same
// tile with the verbatim 16-byte Q4_K header per (group, channel) and
// dequantize through DequantW4A8MixedToBf16Kernel.
void DequantToBf16(QuantType type, GgufLayout layout, const void* matrix,
                   std::size_t m, std::size_t k, std::size_t row_bytes,
                   void* out, hipStream_t stream);

// out[i] = BF16(in[i]), nearest even, for `count` values.
void ActivationsToBf16(const float* in, void* out, std::size_t count,
                       hipStream_t stream);

enum class OutputMode : std::uint8_t {
  kFloat,        // hipBLASLt BF16 x BF16 -> FP32 output
  kBf16Widened,  // BF16 output, widened to FP32 by a kernel
};

class FastPrefill {
public:
  using Log = std::function<void(std::string_view)>;

  // Allocates the BF16 weight scratch and chunk input of `plan` and
  // hipBLASLt's workspace; with `float_output` asks hipBLASLt for the
  // FP32-output product on every projection shape of `config` at the chunk
  // size, and logs which output it chose. The BF16 output buffer is
  // allocated only when the FP32 output is not used.
  FastPrefill(const GgufTextConfig& config,
              const gguf_plan::FastPrefillPlan& plan, bool float_output,
              const Log& log);
  FastPrefill(const FastPrefill&) = delete;
  FastPrefill& operator=(const FastPrefill&) = delete;

  OutputMode output_mode() const { return mode_; }
  // Device bytes this route holds now (scratch, buffers, workspace).
  std::uint64_t AllocatedBytes() const;

  // Before the first chunk of an append: drops hipBLASLt's cached plans when
  // too many row counts have been seen (waits for `stream` first).
  void BeginAppend(hipStream_t stream);

  // out [rows][w.rows] FP32 = in [rows][w.cols] x w^T. `in` and `out` hold
  // at least the plan's chunk rows; the product runs on `rows` rounded up to
  // a multiple of 64 (the extra rows are computed from whatever the buffers
  // hold and ignored), so few hipBLASLt plans exist.
  void Project(const GgufDeviceTensor& w, const float* in, float* out,
               std::size_t rows, hipStream_t stream, GgufProfiler& profiler);

private:
  bool UseFloat(std::size_t rows, std::size_t m, std::size_t k);

  gguf_plan::FastPrefillPlan plan_;
  OutputMode mode_ = OutputMode::kBf16Widened;
  Log log_;
  native::Blas blas_;
  native::DeviceBuffer weights_, input_, output_;
  std::set<std::tuple<std::size_t, std::size_t, std::size_t>> no_float_;
};

}  // namespace muse_glimmer::prefill_fast
