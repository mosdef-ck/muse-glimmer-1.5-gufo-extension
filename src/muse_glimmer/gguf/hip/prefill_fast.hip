// Own work (MIT); see prefill_fast.hpp. The block decode is the vendored
// Gufo one (third_party/gufo-qwen-kernels quant_blocks.hpp, MIT, Gufo v0.41.0
// 06aea4c) through prefill_fast_decode.hpp; the product is native::Blas.
#pragma STDC FP_CONTRACT OFF
#pragma clang fp contract(off)

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

#include "muse_glimmer/gguf/hip/prefill_fast.hpp"
#include "muse_glimmer/gguf/hip/prefill_fast_decode.hpp"
#include "muse_glimmer/hip/launch_geometry.hpp"

namespace muse_glimmer::prefill_fast {
namespace {

constexpr unsigned kThreads = 256;
// hipBLASLt plans kept across appends (5 shapes x the row counts seen).
constexpr std::size_t kKeepPlans = 96;
// Rows of a fast product are padded to this multiple (fewer plans).
constexpr std::size_t kRowQuantum = gguf_plan::kChunkRows;

void CheckLaunch(const char* what) {
  const auto status = hipGetLastError();
  if (status != hipSuccess)
    throw std::runtime_error(std::string("Muse-Glimmer fast prefill ") + what +
                             ": " + hipGetErrorString(status));
}

dim3 Grid(std::size_t count) {
  const auto grid = native::PointwiseLaunchGrid(count, kThreads);
  return dim3(grid.x, grid.y);
}

__device__ std::size_t Index() {
  return (static_cast<std::size_t>(blockIdx.y) * gridDim.x + blockIdx.x) *
             blockDim.x +
         threadIdx.x;
}

// Sixteen BF16 values as two 16-byte stores (rows are whole sub-blocks, so
// every store is 32-byte aligned).
__device__ void StoreSixteenBf16(const numerics::Bf16 values[16], uint4* out,
                                 std::size_t i) {
  uint4 words[2];
  for (int w = 0; w < 2; ++w) {
    const auto* v = values + w * 8;
    words[w].x =
        static_cast<unsigned>(v[0]) | (static_cast<unsigned>(v[1]) << 16);
    words[w].y =
        static_cast<unsigned>(v[2]) | (static_cast<unsigned>(v[3]) << 16);
    words[w].z =
        static_cast<unsigned>(v[4]) | (static_cast<unsigned>(v[5]) << 16);
    words[w].w =
        static_cast<unsigned>(v[6]) | (static_cast<unsigned>(v[7]) << 16);
  }
  out[2 * i] = words[0];
  out[2 * i + 1] = words[1];
}

// One thread per 16-value sub-block: sixteen BF16 values, two 16-byte
// stores (rows are whole sub-blocks, so every store is 32-byte aligned).
// The Q4_K and Q6_K rows take the 32-value kernels below instead; this
// one keeps F32, Q8_0 and Q5_K.
__global__ void DequantToBf16Kernel(QuantType type, const char* matrix,
                                    std::size_t row_bytes,
                                    std::size_t subs_per_row, std::size_t count,
                                    uint4* out) {
  const auto i = Index();
  if (i >= count)
    return;
  const auto row = i / subs_per_row;
  const auto sub = i % subs_per_row;
  numerics::Bf16 values[16];
  DecodeSixteenBf16(type, matrix + row * row_bytes, sub, values);
  StoreSixteenBf16(values, out, i);
}

// Phase 7: the Q4_K and Q6_K rows are 256-value blocks of sixteen
// 16-value sub-blocks. One thread now decodes a whole 32-value sub-block
// -- the two 16-value halves share one (scale, minimum) pair in Q4_K and
// one pair of adjacent scales in Q6_K -- so the block's binary16 scales
// and the packed sub-block scales are read once per 32 values instead of
// once per 16, the 32 code bytes are two contiguous 16-byte loads, and
// the 32 results leave as four 16-byte stores. Every value uses the same
// expressions as DecodeSixteenBf16 (quant_blocks.hpp DecodeQuantSub16 and
// RoundBf16), so the bits are identical (the phase 7 parity test checks
// them against the scalar decode bit for bit).

// Eight BF16 values as one 16-byte store: four __hip_bfloat162 pairs
// whose bits are the RoundBf16 patterns -- a bit reinterpretation, no
// conversion arithmetic anywhere.
__device__ uint4 Bf16x8Words(const numerics::Bf16 values[8]) {
  alignas(16) __hip_bfloat162 pairs[4];
#pragma unroll
  for (int pair = 0; pair < 4; ++pair) {
    pairs[pair].x =
        __ushort_as_bfloat16(static_cast<unsigned short>(values[2 * pair]));
    pairs[pair].y =
        __ushort_as_bfloat16(static_cast<unsigned short>(values[2 * pair + 1]));
  }
  uint4 word;
  __builtin_memcpy(&word, pairs, sizeof(word));
  return word;
}

// Thirty-two BF16 values as four 16-byte stores (the 32-value sub-blocks
// tile every row, so every store is 16-byte aligned).
__device__ void StoreThirtyTwoBf16(const numerics::Bf16 values[32],
                                   uint4* out, std::size_t i) {
  uint4 words[4];
#pragma unroll
  for (int w = 0; w < 4; ++w)
    words[w] = Bf16x8Words(values + w * 8);
  out[4 * i] = words[0];
  out[4 * i + 1] = words[1];
  out[4 * i + 2] = words[2];
  out[4 * i + 3] = words[3];
}

// One 32-value sub-block of a Q4_K row (sb32 = 0..7): the nibbles of the
// two halves sit at the same byte positions, one shift apart by the
// sub-block's parity, over 32 contiguous qs bytes (quant_blocks.hpp
// DecodeQuantSub16, kQ4_K case, for both halves at once).
__device__ void DecodeQ4KSub32(const gufo_kernels::Q4KBlock& blk,
                               unsigned sb32, numerics::Bf16 out[32]) {
  const std::size_t base = static_cast<std::size_t>(sb32 / 2) * 32;
  const unsigned shift = 4U * static_cast<unsigned>(sb32 & 1U);
  std::uint32_t packed[8];
  __builtin_memcpy(packed, blk.qs + base, 32);
  std::uint8_t sc = 0;
  std::uint8_t m = 0;
  gufo_kernels::GetQKScaleMin(sb32, blk.scales, sc, m);
  const float scale =
      gufo_kernels::KqHalfToFloat(blk.d) * static_cast<float>(sc);
  const float offset =
      gufo_kernels::KqHalfToFloat(blk.dmin) * static_cast<float>(m);
  for (unsigned lane = 0; lane < 2; ++lane) {
    for (unsigned i = 0; i < 4; ++i) {
      const std::uint32_t word = packed[lane * 4 + i];
      for (unsigned b = 0; b < 4; ++b) {
        const unsigned nibble = (word >> (8 * b + shift)) & 0x0FU;
        const std::size_t j = lane * 16 + i * 4 + b;
        out[j] = numerics::RoundBf16(
            scale * static_cast<float>(nibble) - offset);
      }
    }
  }
}

// One 32-value sub-block of a Q6_K row (sb32 = 0..7): the two halves read
// 32 contiguous ql and qh bytes at the same shifts and one pair of
// adjacent int8 scales (quant_blocks.hpp DecodeQuantSub16, kQ6_K case).
__device__ void DecodeQ6KSub32(const gufo_kernels::Q6KBlock& blk,
                               unsigned sb32, numerics::Bf16 out[32]) {
  const std::size_t half = sb32 / 4;
  const std::size_t segment = sb32 % 4;
  const std::size_t ql_base = half * 64 + ((segment & 1U) != 0U ? 32 : 0);
  const unsigned ql_shift = (segment >= 2) ? 4U : 0U;
  const unsigned qh_shift = 2U * static_cast<unsigned>(segment);
  std::uint32_t ql_words[8];
  std::uint32_t qh_words[8];
  __builtin_memcpy(ql_words, blk.ql + ql_base, 32);
  __builtin_memcpy(qh_words, blk.qh + half * 32, 32);
  const float d = gufo_kernels::KqHalfToFloat(blk.d);
  for (unsigned lane = 0; lane < 2; ++lane) {
    const std::size_t scale_index = half * 8 + segment * 2 + lane;
    const float scale = d * static_cast<float>(blk.scales[scale_index]);
    for (unsigned i = 0; i < 4; ++i) {
      const std::uint32_t ql_word = ql_words[lane * 4 + i];
      const std::uint32_t qh_word = qh_words[lane * 4 + i];
      for (unsigned b = 0; b < 4; ++b) {
        const unsigned low = (ql_word >> (8 * b + ql_shift)) & 0x0FU;
        const unsigned high = (qh_word >> (8 * b + qh_shift)) & 0x03U;
        // Each byte is 0..63 here, so the code lands in [-32, 31] -- the
        // same value SubBytes' biased subtract produces.
        const std::int32_t code =
            static_cast<std::int32_t>(low | (high << 4U)) - 32;
        const std::size_t j = lane * 16 + i * 4 + b;
        out[j] = numerics::RoundBf16(scale * static_cast<float>(code));
      }
    }
  }
}

__global__ void DequantQ4KToBf16Kernel(const char* matrix,
                                       std::size_t row_bytes,
                                       std::size_t subs_per_row,
                                       std::size_t count, uint4* out) {
  const auto i = Index();
  if (i >= count)
    return;
  const auto row = i / subs_per_row;
  const auto sub = i % subs_per_row;
  const auto* blocks =
      reinterpret_cast<const gufo_kernels::Q4KBlock*>(matrix + row * row_bytes);
  numerics::Bf16 values[32];
  DecodeQ4KSub32(blocks[sub / 8], sub % 8, values);
  StoreThirtyTwoBf16(values, out, i);
}

__global__ void DequantQ6KToBf16Kernel(const char* matrix,
                                       std::size_t row_bytes,
                                       std::size_t subs_per_row,
                                       std::size_t count, uint4* out) {
  const auto i = Index();
  if (i >= count)
    return;
  const auto row = i / subs_per_row;
  const auto sub = i % subs_per_row;
  const auto* blocks =
      reinterpret_cast<const gufo_kernels::Q6KBlock*>(matrix + row * row_bytes);
  numerics::Bf16 values[32];
  DecodeQ6KSub32(blocks[sub / 8], sub % 8, values);
  StoreThirtyTwoBf16(values, out, i);
}

// The W4A8 tile of w4a8.hip (Repack): sixteen output channels per tile, the
// nibbles as [group][slice][channel] packets of sixteen bytes and the factors
// as [group][channel] float2(scale, min) pairs, scale = d * (scales[0] & 63)
// and min = dmin * (scales[4] & 63). The repack copies the stored packets
// unchanged, so the canonical Q4_K layout decides where a value sits
// (quant_blocks.hpp DecodeQuantSub16): the 16-value sub-block `inner` of a
// 256-weight group lives in packet (inner / 4) * 2 + (inner % 2), byte
// `inner % 16`, the odd sub-blocks of a packet pair in the high nibbles.
// The tile's value is scale * q - min, the same product the canonical decode
// and the W4A8 kernels compute (contraction off, so the product rounds to
// FP32 before the difference, as everywhere in this route).
constexpr std::size_t kTileChannels = 16;
constexpr std::size_t kQ4KBlockBytes = 144;
constexpr std::size_t kTileBytes = kTileChannels * kQ4KBlockBytes;
constexpr std::size_t kGroupPacketBytes = 8 * kTileChannels * 16;

__global__ void DequantW4A8ToBf16Kernel(const char* matrix, std::size_t groups,
                                        std::size_t subs_per_row,
                                        std::size_t count, uint4* out) {
  const auto i = Index();
  if (i >= count)
    return;
  const auto row = i / subs_per_row;
  const auto sub = i % subs_per_row;
  const auto group = sub / 16;
  const auto inner = sub % 16;
  const auto tile = row / kTileChannels;
  const auto channel = row % kTileChannels;
  const auto packet = (inner / 4) * 2 + (inner % 2);
  const unsigned shift = static_cast<unsigned>((inner / 2) & 1) * 4;
  const auto* base = matrix + tile * groups * kTileBytes;
  const auto codes = *reinterpret_cast<const uint4*>(
      base + ((group * 8 + packet) * kTileChannels + channel) * 16);
  const auto factors =
      *reinterpret_cast<const float2*>(base + groups * kGroupPacketBytes +
                                       (group * kTileChannels + channel) * 8);
  const unsigned words[4] = {codes.x, codes.y, codes.z, codes.w};
  numerics::Bf16 values[16];
  for (int j = 0; j < 16; ++j) {
    const unsigned nibble = (words[j / 4] >> (8 * (j % 4) + shift)) & 0x0fU;
    values[j] =
        numerics::RoundBf16(factors.x * static_cast<float>(nibble) - factors.y);
  }
  StoreSixteenBf16(values, out, i);
}

// Phase 9: the mixed repack (w4a8.hip RepackMixedLayer) keeps the original
// 16-byte Q4_K header per (group, channel) in the metadata region instead
// of one float2 factor pair.
struct Q4KHeader {
  __half d, dmin;
  std::uint8_t scales[12];
};
static_assert(sizeof(Q4KHeader) == 16);

// The same coalesced 16-channel nibble read as DequantW4A8ToBf16Kernel,
// except each 16-value sub-block decodes with the (scale, minimum) pair of
// its own 32-value slice, GetQKScaleMin(inner / 2) over the verbatim
// header -- the pair the canonical decode (quant_blocks.hpp
// DecodeQuantSub16) uses for the same sub-block.
__global__ void DequantW4A8MixedToBf16Kernel(const char* matrix,
                                             std::size_t groups,
                                             std::size_t subs_per_row,
                                             std::size_t count, uint4* out) {
  const auto i = Index();
  if (i >= count)
    return;
  const auto row = i / subs_per_row;
  const auto sub = i % subs_per_row;
  const auto group = sub / 16;
  const auto inner = sub % 16;
  const auto tile = row / kTileChannels;
  const auto channel = row % kTileChannels;
  const auto packet = (inner / 4) * 2 + (inner % 2);
  const unsigned shift = static_cast<unsigned>((inner / 2) & 1) * 4;
  const auto* base = matrix + tile * groups * kTileBytes;
  const auto codes = *reinterpret_cast<const uint4*>(
      base + ((group * 8 + packet) * kTileChannels + channel) * 16);
  Q4KHeader hdr;
  __builtin_memcpy(&hdr,
                   base + groups * kGroupPacketBytes +
                       (group * kTileChannels + channel) * 16,
                   sizeof(hdr));
  std::uint8_t sc = 0, mn = 0;
  gufo_kernels::GetQKScaleMin(inner / 2, hdr.scales, sc, mn);
  const float scale =
      gufo_kernels::KqHalfToFloat(hdr.d) * static_cast<float>(sc);
  const float offset =
      gufo_kernels::KqHalfToFloat(hdr.dmin) * static_cast<float>(mn);
  const unsigned words[4] = {codes.x, codes.y, codes.z, codes.w};
  numerics::Bf16 values[16];
  for (int j = 0; j < 16; ++j) {
    const unsigned nibble = (words[j / 4] >> (8 * (j % 4) + shift)) & 0x0fU;
    values[j] =
        numerics::RoundBf16(scale * static_cast<float>(nibble) - offset);
  }
  StoreSixteenBf16(values, out, i);
}

// Phase 14A: the coalesced Q6_K tile (w4a8.hip RepackCoalescedQ6K):
// 3360 bytes per (tile of sixteen rows, group of 256 weights) -- the
// sixteen super-scales, the sixteen int8 sub-block scales per
// (sub16, channel) and the 6-bit codes split into low/high nibble
// packets of [slice32][word][channel]. One thread per 16-value
// sub-block: slice32 = inner / 2; an even inner takes the slice's low
// nibbles (its weights 0..15), an odd one the high nibbles (weights
// 16..31); the high 2 bits come from the qh packet byte inner % 8 at
// shift 2 * ((inner / 2) % 4), + 4 for the odd half. Every read
// across the sixteen channels is coalesced, and the value
// float(d) * float(scale) * (q - 32) is the canonical decode exactly
// (contraction off, so the product rounds to FP32 before the BF16
// round, as everywhere in this route).
constexpr std::size_t kQ6KCoalescedTileBytes = 3360;
constexpr std::size_t kQ6KCoalescedScales = 32;
constexpr std::size_t kQ6KCoalescedQl = 288;
constexpr std::size_t kQ6KCoalescedQh = 2336;

__global__ void DequantCoalescedQ6KToBf16Kernel(const char* matrix,
                                                std::size_t groups,
                                                std::size_t subs_per_row,
                                                std::size_t count,
                                                uint4* out) {
  const auto i = Index();
  if (i >= count)
    return;
  const auto row = i / subs_per_row;
  const auto sub = i % subs_per_row;
  const auto group = sub / 16;
  const auto inner = sub % 16;
  const auto tile = row / kTileChannels;
  const auto channel = row % kTileChannels;
  const auto* base =
      matrix + (tile * groups + group) * kQ6KCoalescedTileBytes;
  gufo_kernels::KqHalf d;
  __builtin_memcpy(&d, base + channel * 2, sizeof(d));
  const std::int8_t scale_int = *reinterpret_cast<const std::int8_t*>(
      base + kQ6KCoalescedScales + inner * kTileChannels + channel);
  const float scale = gufo_kernels::KqHalfToFloat(d) * float(scale_int);
  const auto slice = inner >> 1;
  const bool high_half = (inner & 1) != 0;
  numerics::Bf16 values[16];
  for (unsigned w = 0; w < 4; ++w) {
    const unsigned ql_word = *reinterpret_cast<const unsigned*>(
        base + kQ6KCoalescedQl +
        ((slice * 4 + w) * kTileChannels + channel) * 4);
    const unsigned qh_word = *reinterpret_cast<const unsigned*>(
        base + kQ6KCoalescedQh +
        ((slice * 2 + (w & 1)) * kTileChannels + channel) * 4);
    const unsigned shift = 2u * (w >> 1);
    for (unsigned j = 0; j < 4; ++j) {
      const unsigned byte = (ql_word >> (8 * j)) & 0xFFu;
      const unsigned qh_byte = (qh_word >> (8 * j)) & 0xFFu;
      const unsigned code = high_half
                                ? ((byte >> 4) |
                                   (((qh_byte >> (shift + 4)) & 3u) << 4))
                                : ((byte & 0xFu) |
                                   (((qh_byte >> shift) & 3u) << 4));
      values[w * 4 + j] =
          numerics::RoundBf16(scale * float(static_cast<int>(code) - 32));
    }
  }
  StoreSixteenBf16(values, out, i);
}

__global__ void ActivationsToBf16Kernel(const float* in, numerics::Bf16* out,
                                        std::size_t count) {
  const auto i = Index();
  if (i < count)
    out[i] = ActivationBf16(in[i]);
}

std::size_t PaddedRows(std::size_t rows, std::size_t capacity) {
  return std::min((rows + kRowQuantum - 1) / kRowQuantum * kRowQuantum,
                  capacity);
}

}  // namespace

void DequantToBf16(QuantType type, GgufLayout layout, const void* matrix,
                   std::size_t m, std::size_t k, std::size_t row_bytes,
                   void* out, hipStream_t stream) {
  if (!m || !k)
    throw std::invalid_argument("Muse-Glimmer fast prefill: empty matrix");
  if (k % 16 || row_bytes != RowBytes(type, k))
    throw std::invalid_argument(
        "Muse-Glimmer fast prefill: rows must be whole sub-blocks of 16");
  const auto count = m * (k / 16);
  if (layout == GgufLayout::kCoalescedQ6K) {
    // Phase 14A: the coalesced Q6_K tile (w4a8.hip
    // RepackCoalescedQ6K) holds whole 256-weight Q6_K groups in tiles
    // of sixteen rows; the descriptor keeps its canonical row_bytes,
    // checked above.
    if (type != QuantType::kQ6_K || k % 256 || m % 16)
      throw std::invalid_argument(
          "Muse-Glimmer fast prefill: coalesced Q6_K tiles hold whole "
          "Q6_K groups of sixteen rows");
    DequantCoalescedQ6KToBf16Kernel<<<Grid(count), kThreads, 0, stream>>>(
        static_cast<const char*>(matrix), k / 256, k / 16, count,
        static_cast<uint4*>(out));
    CheckLaunch("coalesced Q6_K dequantization");
    return;
  }
  if (layout == GgufLayout::kW4A8 || layout == GgufLayout::kW4A8Mixed ||
      layout == GgufLayout::kCoalescedQ4K) {
    // The W4A8 tile holds whole 256-weight Q4_K groups in tiles of sixteen
    // rows (w4a8.hip RepackLayer / RepackMixedLayer); the descriptor keeps
    // its canonical row_bytes, checked above.
    // Phase 9B: kCoalescedQ4K carries the identical tile (the same
    // RepackMixedLayer output), so the mixed kernel dequantizes it too --
    // the fast prefill gets the coalesced dequant even with --muse-w4a8 off.
    if (type != QuantType::kQ4_K || k % 256 || m % 16)
      throw std::invalid_argument(
          "Muse-Glimmer fast prefill: W4A8 tiles hold whole Q4_K groups of "
          "sixteen rows");
    if (layout == GgufLayout::kW4A8)
      DequantW4A8ToBf16Kernel<<<Grid(count), kThreads, 0, stream>>>(
          static_cast<const char*>(matrix), k / 256, k / 16, count,
          static_cast<uint4*>(out));
    else
      DequantW4A8MixedToBf16Kernel<<<Grid(count), kThreads, 0, stream>>>(
          static_cast<const char*>(matrix), k / 256, k / 16, count,
          static_cast<uint4*>(out));
    CheckLaunch("W4A8 dequantization");
    return;
  }
  if (type == QuantType::kQ4_K || type == QuantType::kQ6_K) {
    // Phase 7: 32 values per thread; both formats' rows are whole
    // 256-value blocks (checked above), so k / 32 is exact.
    const auto sub32 = m * (k / 32);
    if (type == QuantType::kQ4_K)
      DequantQ4KToBf16Kernel<<<Grid(sub32), kThreads, 0, stream>>>(
          static_cast<const char*>(matrix), row_bytes, k / 32, sub32,
          static_cast<uint4*>(out));
    else
      DequantQ6KToBf16Kernel<<<Grid(sub32), kThreads, 0, stream>>>(
          static_cast<const char*>(matrix), row_bytes, k / 32, sub32,
          static_cast<uint4*>(out));
    CheckLaunch("dequantization");
    return;
  }
  DequantToBf16Kernel<<<Grid(count), kThreads, 0, stream>>>(
      type, static_cast<const char*>(matrix), row_bytes, k / 16, count,
      static_cast<uint4*>(out));
  CheckLaunch("dequantization");
}

void ActivationsToBf16(const float* in, void* out, std::size_t count,
                       hipStream_t stream) {
  if (!count)
    return;
  ActivationsToBf16Kernel<<<Grid(count), kThreads, 0, stream>>>(
      in, static_cast<numerics::Bf16*>(out), count);
  CheckLaunch("activation rounding");
}

FastPrefill::FastPrefill(const GgufTextConfig& t,
                         const gguf_plan::FastPrefillPlan& plan,
                         bool float_output, const Log& log)
    : plan_(plan), log_(log) {
  if (blas_.ScratchBytes() != plan_.blas_workspace)
    throw std::logic_error(
        "Muse-Glimmer fast prefill: hipBLASLt workspace is " +
        std::to_string(blas_.ScratchBytes()) + " bytes, the claim counts " +
        std::to_string(plan_.blas_workspace));
  weights_.Resize(plan_.weight_scratch);
  input_.Resize(plan_.input_bf16);
  // Every projection shape (out, in) at the full chunk.
  const std::size_t h = t.hidden, q = t.q_width(), kv = t.kv_width(), m = t.mlp;
  const std::pair<std::size_t, std::size_t> shapes[] = {
      {q, h}, {kv, h}, {h, q}, {m, h}, {h, m}};
  bool all = float_output;
  for (const auto& [out, in] : shapes)
    all = all && blas_.FloatOutputAvailable(plan_.chunk_rows, out, in);
  mode_ = all ? OutputMode::kFloat : OutputMode::kBf16Widened;
  if (mode_ == OutputMode::kBf16Widened)
    output_.Resize(plan_.output_bf16);
  if (log_)
    log_(std::string("Muse-Glimmer GGUF fast prefill: hipBLASLt ") +
         (mode_ == OutputMode::kFloat
              ? "BF16 x BF16 -> FP32 output (probed on every projection "
                "shape at the full chunk)"
          : float_output ? "has no BF16-in FP32-out product for every "
                           "projection shape here: BF16 output, widened "
                           "to FP32"
                         : "BF16 output, widened to FP32 (FP32 output "
                           "turned off)") +
         "; " + std::to_string(AllocatedBytes()) + " bytes allocated");
}

std::uint64_t FastPrefill::AllocatedBytes() const {
  return weights_.size() + input_.size() + output_.size() +
         blas_.ScratchBytes();
}

void FastPrefill::BeginAppend(hipStream_t stream) {
  if (blas_.AttentionPlanCount() <= kKeepPlans)
    return;
  native::Check(hipStreamSynchronize(stream),
                "wait before dropping Muse-Glimmer hipBLASLt plans");
  blas_.TrimPlans(kKeepPlans);
}

bool FastPrefill::UseFloat(std::size_t rows, std::size_t m, std::size_t k) {
  if (mode_ != OutputMode::kFloat)
    return false;
  const auto key = std::make_tuple(rows, m, k);
  if (no_float_.count(key))
    return false;
  if (blas_.FloatOutputAvailable(rows, m, k))
    return true;
  // A row count the probe did not see has no FP32-output algorithm: this
  // shape takes the BF16 output (inside the claim, which counts the buffer).
  no_float_.insert(key);
  output_.Resize(plan_.output_bf16);
  if (log_)
    log_("Muse-Glimmer GGUF fast prefill: no FP32-output product for " +
         std::to_string(rows) + " x " + std::to_string(m) + " x " +
         std::to_string(k) + "; BF16 output widened for this shape");
  return false;
}

void FastPrefill::Project(const GgufDeviceTensor& w, const float* in,
                          float* out, std::size_t rows, hipStream_t stream,
                          GgufProfiler& profiler) {
  const auto m = w.rows, k = w.cols;
  const auto padded = PaddedRows(rows, plan_.chunk_rows);
  if (!rows || rows > plan_.chunk_rows || m * k * 2 > weights_.size() ||
      padded * k * 2 > input_.size() || padded * m * 2 > plan_.output_bf16)
    throw std::logic_error(
        "Muse-Glimmer fast prefill: product larger than the claimed scratch");
  {
    auto scope = profiler.Time(GgufStage::kDequant);
    DequantToBf16(w.type, w.layout, w.data, m, k, w.row_bytes, weights_.data(),
                  stream);
  }
  {
    auto scope = profiler.Time(GgufStage::kConvert);
    ActivationsToBf16(in, input_.data(), padded * k, stream);
  }
  if (UseFloat(padded, m, k)) {
    blas_.LinearFloatOutput(input_.data(), weights_.data(), out, padded, m, k,
                            stream);
    return;
  }
  blas_.Linear(input_.data(), weights_.data(), output_.data(), padded, m, k,
               stream);
  auto scope = profiler.Time(GgufStage::kConvert);
  native::Bf16ToFloat(output_.data(), out, padded * m, stream);
}

}  // namespace muse_glimmer::prefill_fast
