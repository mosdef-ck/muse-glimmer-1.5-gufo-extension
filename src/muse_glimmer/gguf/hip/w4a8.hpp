// SPDX-License-Identifier: MIT
// Opt-in dynamic INT8 activations on Meta's 1.5 target Q4_K layout.
#pragma once

#include <array>
#include <span>

#include "muse_glimmer/gguf/gguf_plan.hpp"
#include "muse_glimmer/gguf/hip/gguf_device_model.hpp"

namespace muse_glimmer::w4a8 {

// Shared by W4A8 and exact FP32. The target checks the official model
// configuration first. The DFlash-2 drafter scans its own matrices
// separately and falls back on any unsupported shape, type or group.
bool IsUniformCandidate(const GgufFiles& files);
bool HasUniformGroups(std::span<const GgufDeviceTensor> weights,
                      hipStream_t stream);

// Phase 9B: the lossless coalesced product over a kCoalescedQ4K tile (the
// kW4A8Mixed tiling produced by RepackMixedLayer): rows == 1 takes the FP32
// GEMV, rows >= 2 the FP16-WMMA panel. x holds rows x w.cols FP32
// activations, y receives rows x w.rows FP32 outputs. No INT8 activation
// quantization is involved anywhere.

void CoalescedMatmul(const GgufDeviceTensor& w, const float* x, float* y,
                     std::size_t rows, hipStream_t stream);

// Phase 9: true for the official 1.5 configuration whose tensors are all
// supported (Q4_K, Q5_K, Q6_K or F32) with at least one Q4_K layer matrix.
// Its Q4_K layer matrices take the mixed W4A8 tiling; the Q6_K matrices and
// everything else stay canonical.
bool IsW4A8MixedCandidate(const GgufFiles& files);

// Convert a verified layer matrix in place. The owner marks its
// descriptor kW4A8 after enqueueing this operation.
void RepackLayer(void* data, const GgufDeviceTensor& w, hipStream_t stream);

// Phase 9: the mixed Q4_K/Q6_K models. The same [group][slice][channel]
// nibble transpose as RepackLayer, except the sixteen metadata bytes of one
// (group, channel) keep the original Q4_K header (d, dmin and the twelve
// packed scale bytes) verbatim, so every slice decodes its own (scale,
// minimum) pair. Only Q4_K layer matrices of a supported shape are repacked;
// the owner marks their descriptor kW4A8Mixed and leaves the rest canonical.
void RepackMixedLayer(void* data, const GgufDeviceTensor& w,
                      hipStream_t stream);

// Phase 10B: the Q4_0 DFlash-2 drafters. Eight consecutive Q4_0Block
// structs (18 bytes each: one FP16 scale and sixteen nibble bytes) fill
// exactly one group of one channel of the tile -- 144 bytes -- so the
// repack is in place with no extra weight memory: the even packet of a
// block pair carries the low nibbles of both blocks (weights 0..15), the
// odd packet their high nibbles (weights 16..31), and one 16-byte packet
// of eight verbatim Q4_0 scales sits per (group, channel). Only Q4_0
// matrices of a supported shape are repacked; the owner marks their
// descriptor kW4A8Q40.
void RepackQ40Layer(void* data, const GgufDeviceTensor& w,
                    hipStream_t stream);

// Phase 14A: the coalesced Q6_K tiling. Sixteen output rows and 256
// weights fill one 3360-byte tile -- exactly sixteen stored Q6KBlocks,
// so the repack is in place with no extra weight memory: the sixteen
// super-scales, the sixteen int8 sub-block scales per (sub-block,
// channel) and the 6-bit codes split into low and high nibble packets
// of [slice32][word][channel], every one of them read as sixteen
// contiguous channels. Only Q6_K matrices with rows % 16 == 0 and
// cols % 256 == 0 are repacked; the owner marks their descriptor
// kCoalescedQ6K.
void RepackCoalescedQ6K(void* data, const GgufDeviceTensor& w,
                        hipStream_t stream);

// Phase 14A: the lossless product over a kCoalescedQ6K tile. rows == 1
// takes the FP32 GEMV (one block per sixteen-channel tile, Split-K=4
// with atomic accumulation for the narrow matrices), rows >= 2 the
// FP16-WMMA panel (Split-K=4 for rows <= 16 on m <= 6656, plain
// stores otherwise). x holds rows x w.cols FP32 activations, y
// receives rows x w.rows FP32 outputs.
void CoalescedQ6KMatmul(const GgufDeviceTensor& w, const float* x, float* y,
                        std::size_t rows, hipStream_t stream);

// Phase 9B: the lossless coalesced product over a kCoalescedQ4K tile (the
// kW4A8Mixed tiling produced by RepackMixedLayer): rows == 1 takes the FP32
// GEMV, rows >= 2 the FP16-WMMA panel. x holds rows x w.cols FP32
// activations, y receives rows x w.rows FP32 outputs. No INT8 activation
// quantization is involved anywhere.

void CoalescedMatmul(const GgufDeviceTensor& w, const float* x, float* y,
                     std::size_t rows, hipStream_t stream);

// Phase 15D: the fused FFN gate+up+SwiGLU product over two kCoalescedQ4K
// tiles (Splits = 1: one launch, no host zeroing, no atomics). x holds
// rows x gate.cols FP32 activations; out receives the rows x gate.rows
// silu(gate) * up product. Both matrices must share one shape; rows == 1
// stays on the CoalescedMatmul GEMV route.
void CoalescedQ4KSwiGlu(const GgufDeviceTensor& gate,
                        const GgufDeviceTensor& up, const float* x,
                        float* out, std::size_t rows, hipStream_t stream);

// One engine stream owns this workspace. Prepare once at each activation
// boundary, then reuse the packed rows until the next boundary.
class Workspace {
public:
  static constexpr std::size_t kMaxWidth = 19968;
  static constexpr std::size_t kBytes =
      gguf_plan::kChunkRows *
      (kMaxWidth + kMaxWidth / 32 * sizeof(float) + sizeof(float));
  void Allocate(hipStream_t stream);
  // Passing a norm weight fuses the hidden-state RMS norm into the pack.
  // For a gated projection, other is the 4096-wide attention gate or
  // the 19968-wide FFN up projection. The original FP32 inputs are retained.
  void Prepare(const float* in, std::size_t rows, std::size_t width,
               hipStream_t stream, const float* norm_weight = nullptr,
               float eps = 0.F, GgufLayout layout = GgufLayout::kCanonical,
               const float* other = nullptr);
  // Output capacity must cover gguf_plan::PaddedRows(rows) rows.
  void Project(const GgufDeviceTensor& w, float* out, hipStream_t stream) const;
  // Q, gate, K and V share one 6656-wide packed activation. Each output
  // requires its own PaddedRows(rows) by matrix.rows allocation.
  void ProjectAttention(const std::array<GgufDeviceTensor, 4>& weights,
                        const std::array<float*, 4>& outputs,
                        hipStream_t stream) const;

private:
  template<class Outputs, bool Mixed = false, bool Q40 = false>
  void ProjectTiles(Outputs outputs, int channels, hipStream_t stream) const;
  native::DeviceBuffer packed_, sums_, scales_;
  std::size_t rows_ = 0, width_ = 0;
  GgufLayout layout_ = GgufLayout::kCanonical;
};

}  // namespace muse_glimmer::w4a8
