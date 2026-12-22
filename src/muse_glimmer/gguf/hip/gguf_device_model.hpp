// The GGUF weights on the device. Own work (MIT). Every tensor is uploaded
// as stored in the file (K-quant blocks unchanged, F32 norm weights), one
// device allocation per tensor, through the SDK's WeightUpload (the same use
// as hip/device_model.hip: the file is opened read-only and never mapped).
// Verified uniform layer matrices can then be tiled in place.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string_view>
#include <vector>

#include "muse_glimmer/gguf/gguf_files.hpp"
#include "muse_glimmer/hip/native_ops.hpp"

namespace muse_glimmer {

// kW4A8Mixed (Phase 9): the mixed Q4_K/Q6_K models. The Q4_K layer
// matrices take the W4A8 tiling with their original 16-byte Q4_K
// headers kept per (group, channel); every other tensor stays
// kCanonical and reads through the canonical kernels.

// kCoalescedQ4K (Phase 9B): the identical binary tile layout as
// kW4A8Mixed -- 144 bytes per 256 weights of [group][slice][channel]
// nibble packets plus the verbatim 16-byte Q4_K header per (group,
// channel) -- produced by w4a8::RepackMixedLayer, but marked for the
// lossless readers: the fast prefill dequantizes the tile to BF16
// (prefill_fast.hip) and the exact-route projections run
// w4a8::CoalescedMatmul (FP32 GEMV / FP16 WMMA) on FP32 activations
// with no INT8 quantization.
// kW4A8Q40 (Phase 10B): the Q4_0 DFlash-2 drafters. Every Q4_0 block
// projection of the drafter's blocks takes the identical [group]
// [slice][channel] nibble tiling with one 16-byte packet of eight
// verbatim Q4_0 scales per (group, channel); the fc projection (33280
// wide, beyond the workspace) stays kCanonical.
// kCoalescedQ6K (Phase 14A): the Q6_K matrices of the mixed and
// coalesced-Q4_K routes. 3360 bytes -- exactly sixteen 210-byte
// Q6KBlocks -- per (tile of sixteen rows, group of 256 weights): the
// sixteen super-scales, the sixteen int8 sub-block scales and the
// split low/high nibbles transposed to [slice32][word][channel], so
// every read across the sixteen channels is one coalesced transaction
// (w4a8.hip: RepackCoalescedQ6K, CoalescedQ6KMatmul; prefill_fast.hip
// dequantizes the tile to BF16).
enum class GgufLayout {
  kCanonical,
  kW4A8,
  kW4A8Mixed,
  kCompact,
  kCoalescedQ4K,
  kW4A8Q40,
  kCoalescedQ6K,
};

struct GgufDeviceTensor {
  const void* data = nullptr;
  QuantType type = QuantType::kF32;
  std::size_t cols = 0;       // row width (the input side of a matrix)
  std::size_t rows = 0;       // row count (its output side)
  std::size_t row_bytes = 0;  // bytes of one stored row
  GgufLayout layout = GgufLayout::kCanonical;
  const float* f32() const { return static_cast<const float*>(data); }
};

class GgufDeviceModel {
public:
  using Log = std::function<void(std::string_view)>;

  // Allocates every tensor first (an out-of-memory stops before any read),
  // then uploads them. The device memory claim is printed by the caller
  // before this runs.
  GgufDeviceModel(const GgufFiles& files, const Log& log);
  GgufDeviceModel(const GgufDeviceModel&) = delete;
  GgufDeviceModel& operator=(const GgufDeviceModel&) = delete;

  const GgufDeviceTensor& Get(GgufRole role, int layer = -1) const;
  // Only after the full uniform-group scan. Leaves embeddings, the shared
  // output head and all norm weights in their canonical layout.
  void RepackLayers(GgufLayout layout, hipStream_t stream);
  std::uint64_t ResidentBytes() const noexcept { return resident_; }
  double upload_seconds() const noexcept { return upload_seconds_; }

private:
  std::size_t Index(GgufRole role, int layer) const;

  std::size_t layers_ = 0;
  std::vector<native::DeviceBuffer> buffers_;
  std::vector<GgufDeviceTensor> tensors_;
  std::uint64_t resident_ = 0;
  double upload_seconds_ = 0.0;
};

}  // namespace muse_glimmer
