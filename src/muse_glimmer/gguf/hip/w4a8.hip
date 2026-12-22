// SPDX-License-Identifier: MIT
#pragma STDC FP_CONTRACT OFF
#pragma clang fp contract(off)

#include <hip/hip_fp16.h>

#include <algorithm>
#include <stdexcept>
#include <type_traits>

#include "muse_glimmer/gguf/components.hpp"
#include "muse_glimmer/gguf/hip/w4a8.hpp"
#include "muse_glimmer/gguf/hip/w4a8_kernels.hpp"
#include "third_party/gufo-qwen-kernels/quant_blocks.hpp"

namespace muse_glimmer::w4a8 {
namespace {
using native::Check;

// The shared head stays in GGUF layout. The tiled body uses WMMA for
// every multi-token projection, with unused partials omitted.
constexpr std::size_t kHeadWmmaMinRows = 8;
using I32x4 = int __attribute__((ext_vector_type(4)));
using I32x8 = int __attribute__((ext_vector_type(8)));

// The original allocation for sixteen output channels is 16*groups*144
// bytes. Store the nibbles as [group][slice][channel][16 bytes], then
// [group][channel] pairs of FP32 factors. The last 16*groups*8 bytes
// are unused. A WMMA operand now reads sixteen adjacent packets.
constexpr int kChannels = 16;
// Phase 9: the first sixteen bytes of a Q4 block -- the two FP16 factors
// and the twelve packed scale bytes. RepackMixedLayer keeps this verbatim
// per (group, channel) in the metadata region, so each slice can decode its
// own (scale, minimum) pair (gufo_kernels::GetQKScaleMin) instead of the
// single pair the uniform scan verified.
struct Q4KHeader {
  __half d, dmin;
  unsigned char scales[12];
};
static_assert(sizeof(Q4KHeader) == 16);

// Phase 10B: the eight FP16 scales of eight consecutive Q4_0 blocks --
// one (group, channel) of the Q4_0 drafter tiling -- stored verbatim as
// one 16-byte packet. Q4_0 weights are d * (q - 8) with q the unsigned
// nibble, so the minimum of a slice is 8 * d (SliceFactorsQ40).
struct Q40Header {
  __half d[8];
};
static_assert(sizeof(Q40Header) == 16);

struct LayerTile {
  const uint4* packets;
  const float2* params;
  // Phase 9: [group][channel] original Q4_K headers, one 16-byte packet
  // each, in the metadata region (the uniform route's float2 pairs live in
  // the same region, half as wide).
  const uint4* headers;

  __device__ LayerTile(const Q4* weights, int groups, int column,
                       unsigned block) {
    const auto* base = weights + block * kChannels * groups;
    packets = reinterpret_cast<const uint4*>(base) + column;
    params = reinterpret_cast<const float2*>(base) + kChannels * groups * 16 +
             column;
    // The code region is packets*16 bytes = groups*128 16-byte packets;
    // entry (group, column) of the mixed metadata sits at packet
    // groups*128 + group*16 + column.
    headers = reinterpret_cast<const uint4*>(base) + kChannels * groups * 8 +
              column;
  }

  __device__ uint4 Codes(int group, int slice) const {
    return packets[(group * 8 + slice) * kChannels];
  }
  __device__ float2 Factors(int group) const {
    return params[group * kChannels];
  }
  // Phase 9: the verbatim header of (group, column) and the (scale,
  // minimum) pair of this thread's slice within it.
  __device__ Q4KHeader Header(int group) const {
    Q4KHeader hdr;
    const auto entry = headers[group * kChannels];
    __builtin_memcpy(&hdr, &entry, sizeof(hdr));
    return hdr;
  }
  __device__ float2 SliceFactors(int group, int slice) const {
    const auto hdr = Header(group);
    unsigned char sc = 0, mn = 0;
    gufo_kernels::GetQKScaleMin(slice, hdr.scales, sc, mn);
    return make_float2(float(hdr.d) * float(sc), float(hdr.dmin) * float(mn));
  }
  // Phase 10B: the verbatim scale header of (group, channel) and the
  // (scale, 8 * scale) pair of one Q4_0 slice within it.
  __device__ Q40Header HeaderQ40(int group) const {
    Q40Header hdr;
    const auto entry = headers[group * kChannels];
    __builtin_memcpy(&hdr, &entry, sizeof(hdr));
    return hdr;
  }
  __device__ float2 SliceFactorsQ40(int group, int slice) const {
    const float d = float(HeaderQ40(group).d[slice]);
    return make_float2(d, 8.0F * d);
  }
};

// One block owns a whole tile. Every packet and both factors are in
// registers before any writes to the original allocation. Four adjacent
// lanes load four 16-byte packets from one row.
constexpr int kRepackThreads = 1024;
// Mixed (Phase 9): the same nibble transpose, except the metadata loop
// keeps each (group, channel)'s original 16-byte Q4_K header verbatim --
// one 16-byte packet per entry at I32x4 index packets + i, where the
// uniform route stores one float2 at float2 index 2*packets + i.
template<int Groups, bool Mixed = false>
__global__ __launch_bounds__(kRepackThreads) void Repack(Q4* weights) {
  constexpr int blocks = Groups * kChannels;
  constexpr int packets = blocks * 8;
  constexpr int rounds = (packets + kRepackThreads - 1) / kRepackThreads;
  constexpr int metadata = (blocks + kRepackThreads - 1) / kRepackThreads;
  const int t = threadIdx.x;
  Q4* tile = weights + blockIdx.x * blocks;
  // Use native 128-bit vectors here. HIP's uint4 wrapper placed this
  // array in scratch memory for Groups=78 on gfx1151.
  I32x4 codes[rounds];
  std::conditional_t<Mixed, I32x4, float2> meta[metadata];
#pragma unroll
  for (int j = 0; j < rounds; ++j) {
    const int i = t + j * kRepackThreads;
    if (i < packets) {
      const int channel = (i / 4) % kChannels;
      const int p = i / (4 * kChannels) * 4 + i % 4;
      const auto& b = tile[channel * Groups + p / 8];
      codes[j] = reinterpret_cast<const I32x4*>(b.qs)[p % 8];
    }
  }
#pragma unroll
  for (int j = 0; j < metadata; ++j) {
    const int i = t + j * kRepackThreads;
    if (i < blocks) {
      const auto& b = tile[(i % kChannels) * Groups + i / kChannels];
      if constexpr (Mixed) {
        __builtin_memcpy(&meta[j], &b, sizeof(Q4KHeader));
      } else {
        meta[j] = make_float2(float(b.d) * (b.scales[0] & 63u),
                              float(b.dmin) * (b.scales[4] & 63u));
      }
    }
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < rounds; ++j) {
    const int i = t + j * kRepackThreads;
    if (i < packets) {
      const int channel = (i / 4) % kChannels;
      const int p = i / (4 * kChannels) * 4 + i % 4;
      reinterpret_cast<I32x4*>(tile)[p * kChannels + channel] = codes[j];
    }
  }
#pragma unroll
  for (int j = 0; j < metadata; ++j) {
    const int i = t + j * kRepackThreads;
    if (i < blocks) {
      if constexpr (Mixed)
        reinterpret_cast<I32x4*>(tile)[packets + i] = meta[j];
      else
        reinterpret_cast<float2*>(tile)[2 * packets + i] = meta[j];
    }
  }
}

// Phase 10B: the Q4_0 DFlash-2 drafter matrices. Eight consecutive
// Q4_0Block structs (18 bytes: one FP16 scale and sixteen nibble bytes)
// fill exactly 144 bytes -- one group of one channel of the tile -- so
// this repack is in place with no extra weight memory. One block owns
// sixteen output channels: every thread first reads the two 16-byte
// nibble runs and the eight scales its destination packets need into
// registers, then writes the [group][slice][channel] packets and the
// [group][channel] scale headers. The even packet of a block pair (2m,
// 2m+1) carries the low nibbles of both blocks -- weights 0..15 of each
// -- and the odd packet their high nibbles, weights 16..31; the W4A8
// kernels pair packet 2m low nibbles with activation packet 4m and its
// high nibbles with packet 4m + 2, the Q4_K mapping exactly. A single
// Q4_0Block is 18 bytes and never 16-byte aligned, so the reads go
// through __builtin_memcpy as the Q4_0 GEMV does.
template<int Groups>
__global__ __launch_bounds__(kRepackThreads) void RepackQ40(void* weights) {
  constexpr int blocks = Groups * kChannels;
  constexpr int packets = blocks * 8;
  constexpr int rounds = (packets + kRepackThreads - 1) / kRepackThreads;
  constexpr int metadata = (blocks + kRepackThreads - 1) / kRepackThreads;
  const int t = threadIdx.x;
  auto* tile = static_cast<unsigned char*>(weights) +
               static_cast<std::size_t>(blockIdx.x) * blocks * 144;
  I32x4 codes[rounds];
  I32x4 meta[metadata];
#pragma unroll
  for (int j = 0; j < rounds; ++j) {
    const int i = t + j * kRepackThreads;
    if (i < packets) {
      const int channel = (i / 4) % kChannels;
      const int p = i / (4 * kChannels) * 4 + i % 4;
      const int m = p / 2;
      const auto* src = tile + channel * Groups * 144 + m * 36;
      unsigned words0[4], words1[4];
      __builtin_memcpy(words0, src + 2, 16);
      __builtin_memcpy(words1, src + 20, 16);
      I32x4 out;
      auto* nib = reinterpret_cast<unsigned*>(&out);
      if (p & 1) {
        for (int k = 0; k < 4; ++k)
          nib[k] =
              ((words0[k] >> 4) & 0x0F0F0F0FU) | (words1[k] & 0xF0F0F0F0U);
      } else {
        for (int k = 0; k < 4; ++k)
          nib[k] =
              (words0[k] & 0x0F0F0F0FU) | ((words1[k] << 4) & 0xF0F0F0F0U);
      }
      codes[j] = out;
    }
  }
#pragma unroll
  for (int j = 0; j < metadata; ++j) {
    const int i = t + j * kRepackThreads;
    if (i < blocks) {
      const int channel = i % kChannels;
      const int group = i / kChannels;
      const auto* src = tile + channel * Groups * 144 + group * 144;
      Q40Header hdr;
      for (int s = 0; s < 8; ++s)
        __builtin_memcpy(&hdr.d[s], src + s * 18, 2);
      __builtin_memcpy(&meta[j], &hdr, sizeof(hdr));
    }
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < rounds; ++j) {
    const int i = t + j * kRepackThreads;
    if (i < packets) {
      const int channel = (i / 4) % kChannels;
      const int p = i / (4 * kChannels) * 4 + i % 4;
      reinterpret_cast<I32x4*>(tile)[p * kChannels + channel] = codes[j];
    }
  }
#pragma unroll
  for (int j = 0; j < metadata; ++j) {
    const int i = t + j * kRepackThreads;
    if (i < blocks)
      reinterpret_cast<I32x4*>(tile)[packets + i] = meta[j];
  }
}

struct Projection {
  static constexpr bool grouped = false;
  const Q4* weights;
  float* out;
  int channels;

  __device__ Projection Select(unsigned&) const { return *this; }
};

struct Attention {
  static constexpr bool grouped = true;
  const Q4* weights[4];
  float* out[4];

  // A workgroup always belongs to a single matrix. Q and gate occupy
  // 256 blocks each, K and V 16 each. Convert to a matrix-local block.
  __device__ Projection Select(unsigned& block) const {
    const bool small = block >= 512;
    const int index = small ? (block >= 528 ? 3 : 2) : (block >= 256 ? 1 : 0);
    block &= small ? 15 : 255;
    return {weights[index], out[index], small ? 256 : 4096};
  }
};

// One wave computes four columns of a single token. The four group sums
// stay in registers, then eight lanes reduce the slices as in dot().
template<class Outputs, bool Mixed = false, bool Q40 = false>
__global__ __launch_bounds__(128) void LayerGemv(
    Outputs outputs, const uint4* __restrict__ codes,
    const float* __restrict__ sums, const float* __restrict__ scales,
    int group_count) {
  unsigned block = blockIdx.x;
  const auto dst = outputs.Select(block);
  const int groups = Outputs::grouped ? 6656 / 256 : group_count;
  const int lane = threadIdx.x % 32, slice = lane / 4;
  const int column = (threadIdx.x / 32) * 4 + lane % 4;
  const LayerTile tile(dst.weights, groups, column, block);
  const int packet = (slice / 2) * 4 + slice % 2;
  float acc[4] = {};
  for (int base = 0; base < groups; base += 4) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int g = base + j;
      if (g >= groups)
        continue;
      if constexpr (Mixed || Q40) {
        const int sb0 = slice & ~1;
        float2 dm0, dm1;
        if constexpr (Q40) {
          dm0 = tile.SliceFactorsQ40(g, sb0);
          dm1 = tile.SliceFactorsQ40(g, sb0 + 1);
        } else {
          dm0 = tile.SliceFactors(g, sb0);
          dm1 = tile.SliceFactors(g, sb0 + 1);
        }
        const int offset = g * 16 + packet;
        const int2 z =
            Dot32Pairs(tile.Codes(g, slice), codes[offset], codes[offset + 2]);
        const float mn = (slice & 1) ? dm1.y : dm0.y;
        acc[j] +=
            (float(z.x) * dm0.x + float(z.y) * dm1.x) - sums[g * 8 + slice] * mn;
      } else {
        const auto dm = tile.Factors(g);
        const int offset = g * 16 + packet;
        const int z =
            Dot32(tile.Codes(g, slice), codes[offset], codes[offset + 2]);
        acc[j] += float(z) * dm.x - sums[g * 8 + slice] * dm.y;
      }
    }
  }
  float sum = (acc[0] + acc[2]) + (acc[1] + acc[3]);
#pragma unroll
  for (int i = 16; i >= 4; i /= 2)
    sum += __shfl_xor(sum, i);
  if (lane < 4)
    dst.out[block * kChannels + column] = sum * scales[0];
}

// Each workgroup produces sixteen output channels for one, two or four 16-token
// tiles. Groups of eight waves cover the same eight slices of each 256-weight
// group as dot4's lanes. Keep its four interleaved FP32 sums per slice and
// the full XOR reduction order. A single integer sum over the whole group
// would change rounding between prefill and decode.
template<int Tiles, int Rows, int Waves, bool Tiled, int FfnWidth,
         class Outputs, bool Mixed = false, bool Q40 = false>
__global__ __launch_bounds__(32 * Waves) void Wmma(
    Outputs outputs, const I32x4* __restrict__ panel,
    const float* __restrict__ panel_sums, const float* __restrict__ scales,
    int group_count, int first_tile) {
  unsigned block = blockIdx.x;
  const auto [weights, out, channels] = outputs.Select(block);
  static_assert(Tiles != 4 || (Tiled && Waves == 32 && !Outputs::grouped &&
                               (FfnWidth == 6656 || FfnWidth == 19968)));
  const int groups = Tiles == 4         ? FfnWidth / 256
                     : Outputs::grouped ? 6656 / 256
                                        : group_count;
  const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int column = lane % 16, half_id = lane / 16;
  const int row = block * kChannels + column;
  const int tile = first_tile + blockIdx.y * Tiles;
  static_assert(Waves == 8 || Waves == 16 || Waves == 32);
  static_assert(Rows == 16 || Tiles == 1);
  const LayerTile layer(weights, groups, column, block);
  constexpr int pairs = (Rows + 1) / 2;
  constexpr int parts = 32 / Waves;
  const int slice = wave % 8;
  const int packet = (slice / 2) * 4 + slice % 2;
  float acc[Tiles][parts][pairs] = {};
  for (int base = wave / 8; base < groups; base += 4) {
#pragma unroll
    for (int u = 0; u < parts; ++u) {
      // With 16 waves each pair of slices handles groups (0,2) and
      // (1,3), preserving the first XOR step in registers.
      const int g = base + u * (Waves / 8);
      if (g >= groups)
        continue;
      I32x4 w;
      float d = 0.F, d_hi = 0.F, mn = 0.F;
      if constexpr (Tiled) {
        w = __builtin_bit_cast(I32x4, layer.Codes(g, slice));
        if constexpr (Mixed || Q40) {
          const int sb0 = slice & ~1;
          float2 dm0, dm1;
          if constexpr (Q40) {
            dm0 = layer.SliceFactorsQ40(g, sb0);
            dm1 = layer.SliceFactorsQ40(g, sb0 + 1);
          } else {
            dm0 = layer.SliceFactors(g, sb0);
            dm1 = layer.SliceFactors(g, sb0 + 1);
          }
          d = dm0.x;
          d_hi = dm1.x;
          mn = (slice & 1) ? dm1.y : dm0.y;
        } else {
          const auto dm = layer.Factors(g);
          d = dm.x;
          mn = dm.y;
        }
      } else {
        const auto& b = weights[row * groups + g];
        w = reinterpret_cast<const I32x4*>(b.qs)[slice];
        d = float(b.d) * (b.scales[0] & 63u);
        mn = float(b.dmin) * (b.scales[4] & 63u);
      }
#pragma unroll
      for (int t = 0; t < Tiles; ++t) {
        const int group = (tile + t) * groups + g;
        const int off = (group * 16 + packet) * 16 + column;
        const float sum = panel_sums[(group * 8 + slice) * 16 + column];
        // Duplicate the operands in the two halves of a wave. Each
        // half returns the even or odd token rows of the 16x16 tile.
        if constexpr (Mixed || Q40) {
          I32x8 z0 = {}, z1 = {};
          z0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
              true, panel[off], false, w & 0x0f0f0f0f, z0, false);
          z1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
              true, panel[off + 32], false, (w >> 4) & 0x0f0f0f0f, z1, false);
#pragma unroll
          for (int i = 0; i < pairs; ++i)
            acc[t][u][i] += (float(z0[i]) * d + float(z1[i]) * d_hi) -
                            __shfl(sum, 2 * i + half_id, 16) * mn;
        } else {
          I32x8 z = {};
          z = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
              true, panel[off], false, w & 0x0f0f0f0f, z, false);
          z = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
              true, panel[off + 32], false, (w >> 4) & 0x0f0f0f0f, z, false);
#pragma unroll
          for (int i = 0; i < pairs; ++i)
            acc[t][u][i] +=
                float(z[i]) * d - __shfl(sum, 2 * i + half_id, 16) * mn;
        }
      }
    }
  }
  // At four tiles all 32 waves together would need 128 KiB of LDS.
  // Store the upper half first. Each lower wave then folds in its
  // partner at distance 16 before the remaining butterfly steps.
  constexpr int reduced = Tiles == 4 ? Waves / 2 : Waves;
  __shared__ float partial[reduced][Tiles][pairs][32];
  if constexpr (Tiles == 4) {
    if (wave >= reduced) {
#pragma unroll
      for (int t = 0; t < Tiles; ++t) {
#pragma unroll
        for (int i = 0; i < pairs; ++i)
          partial[wave - reduced][t][i][lane] = acc[t][0][i];
      }
    }
    __syncthreads();
  }
  if (Tiles != 4 || wave < reduced) {
#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
#pragma unroll
      for (int i = 0; i < pairs; ++i) {
        auto& dst = partial[wave][t][i][lane];
        if constexpr (Tiles == 4)
          dst = acc[t][0][i] + dst;
        else if constexpr (parts == 4)
          dst = (acc[t][0][i] + acc[t][2][i]) + (acc[t][1][i] + acc[t][3][i]);
        else if constexpr (parts == 2)
          dst = acc[t][0][i] + acc[t][1][i];
        else
          dst = acc[t][0][i];
      }
    }
  }
  __syncthreads();
  if (wave >= pairs)
    return;
#pragma unroll
  for (int t = 0; t < Tiles; ++t) {
    float sums[reduced];
#pragma unroll
    for (int j = 0; j < reduced; ++j)
      sums[j] = partial[j][t][wave][lane];
#pragma unroll
    for (int offset = reduced / 2; offset; offset /= 2) {
#pragma unroll
      for (int j = 0; j < offset; ++j)
        sums[j] += sums[j + offset];
    }
    const int token = (tile + t) * 16 + 2 * wave + half_id;
    if (Rows == 16 || token < Rows)
      out[token * channels + row] = sums[0] * scales[token];
  }
}

// Q4_K packs eight pairs of 6-bit factors into 12 bytes. All eight
// pairs must agree. The scale factor can differ from one in UD-Q4_K_XL.
__global__ void CheckGroups(const Q4* blocks, unsigned count, int* invalid) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const auto& b = blocks[i];
  const unsigned s = b.scales[0] & 63u, m = b.scales[4] & 63u;
  bool bad = !isfinite(float(b.d)) || !isfinite(float(b.dmin));
#pragma unroll
  for (int j = 0; j < 4; ++j)
    bad |= b.scales[j] != (s | ((s & 48) << 2)) ||
           b.scales[j + 4] != (m | ((m & 48) << 2)) ||
           b.scales[j + 8] != ((s & 15) | ((m & 15) << 4));
  if (__any(bad) && threadIdx.x % 32 == 0)
    atomicExch(invalid, 1);
}

// Phase 9B: the lossless product helpers. The FP16 WMMA operand mapping
// (lane n carries the A row / B column n; the accumulator eight values
// are the rows 2*i + halfId of its column) is gguf_ops.hip Q4_0WmmaKernel
// exactly; the fragment types are re-declared here because they live in
// that file anonymous namespace.
typedef __fp16 f16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ __fp16 CoalescedHalfBits(unsigned short bits) {
  union {
    unsigned short raw;
    __fp16 value;
  } pun;
  pun.raw = bits;
  return pun.value;
}

// Sixteen contiguous binary16 values of one LDS row as a matrix-core
// operand; the wave32 lane mapping keeps both halves of the wave equal.
__device__ __forceinline__ f16x16 CoalescedWmmaRow(const __half2* row) {
  f16x16 a;
#pragma unroll
  for (unsigned j = 0; j < 8; ++j) {
    const __half2 pair = row[j];
    a[2 * j] = CoalescedHalfBits(static_cast<__half_raw>(pair.x).x);
    a[2 * j + 1] = CoalescedHalfBits(static_cast<__half_raw>(pair.y).x);
  }
  return a;
}

// Phase 9B: the lossless single-row product over the kCoalescedQ4K tile.
// The grid, wave, slice and reduction structure is LayerGemv Mixed, but
// the FP32 activations are read directly: every weight dequantizes to
// FP32 (nibble * scale - minimum) and multiplies its activation, so no
// INT8 activation quantization, no packed activation sums and no per-row
// activation scale enter the product. Slice s of group g owns the two
// 16-value halves of the 32-value sub-blocks sb0 = s & ~1 (low nibbles)
// and sb1 = sb0 + 1 (high nibbles): the low nibble of byte t is the
// weight 32*sb0 + 16*(s & 1) + t and the high nibble the weight 32 above
// it, each half with its own (scale, minimum) pair from the verbatim
// Q4_K header.
// Phase 14B: Split-K for narrow m. AtomicOut splits the group range across
// grid.z (group_step groups per block, the host zeroes y first) so that
// m = 256 (16 column blocks) still fills the 40 CUs; the plain route keeps
// one block per 16 columns and stores its partial sum.
template<bool AtomicOut = false>
__global__ __launch_bounds__(128) void Q4KCoalescedGemvKernel(
    const Q4* __restrict__ weights, const float* __restrict__ x, float* y,
    int group_count, std::size_t group_step = 0) {
  __shared__ float partial[4][kChannels];
  const int block = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int slice = tid >> 4;
  const int column = tid & 15;
  const LayerTile tile(weights, group_count, column, block);
  const int sb0 = slice & ~1;
  const int v_lo = 32 * sb0 + 16 * (slice & 1);
  float acc = 0.F;
  const int g_begin =
      AtomicOut ? static_cast<int>(blockIdx.z) * static_cast<int>(group_step)
                : 0;
  const int g_end =
      AtomicOut
          ? (g_begin + static_cast<int>(group_step) < group_count
                 ? g_begin + static_cast<int>(group_step)
                 : group_count)
          : group_count;
  for (int g = g_begin; g < g_end; ++g) {
    const auto hdr = tile.Header(g);
    unsigned char sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
    gufo_kernels::GetQKScaleMin(sb0, hdr.scales, sc0, mn0);
    gufo_kernels::GetQKScaleMin(sb0 + 1, hdr.scales, sc1, mn1);
    const float d0 = float(hdr.d) * float(sc0);
    const float m0 = float(hdr.dmin) * float(mn0);
    const float d1 = float(hdr.d) * float(sc1);
    const float m1 = float(hdr.dmin) * float(mn1);
    const uint4 code = tile.Codes(g, slice);
    const unsigned words[4] = {code.x, code.y, code.z, code.w};
    const float4* xl4 = reinterpret_cast<const float4*>(x + g * 256 + v_lo);
    const float4* xh4 =
        reinterpret_cast<const float4*>(x + g * 256 + v_lo + 32);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const unsigned pack = words[w];
      const float4 al = xl4[w];
      const float4 ah = xh4[w];
      acc += (float((pack >> 0) & 0xfU) * d0 - m0) * al.x +
             (float((pack >> 4) & 0xfU) * d1 - m1) * ah.x +
             (float((pack >> 8) & 0xfU) * d0 - m0) * al.y +
             (float((pack >> 12) & 0xfU) * d1 - m1) * ah.y +
             (float((pack >> 16) & 0xfU) * d0 - m0) * al.z +
             (float((pack >> 20) & 0xfU) * d1 - m1) * ah.z +
             (float((pack >> 24) & 0xfU) * d0 - m0) * al.w +
             (float((pack >> 28) & 0xfU) * d1 - m1) * ah.w;
    }
  }
  acc += __shfl_xor(acc, 16);
  if (lane < kChannels)
    partial[wave][column] = acc;
  __syncthreads();
  if (tid < kChannels) {
    const float sum = partial[0][column] + partial[1][column] +
                      partial[2][column] + partial[3][column];
    if constexpr (AtomicOut)
      atomicAdd(&y[block * kChannels + column], sum);
    else
      y[block * kChannels + column] = sum;
  }
}

template<int Rows>
__global__ __launch_bounds__(128) void Q4KCoalescedSmallBatchKernel(
    const Q4* __restrict__ weights, const float* __restrict__ x, float* y,
    int group_count, std::size_t m) {
  __shared__ float4 sx[Rows][64];
  __shared__ float partial[4][Rows][kChannels];
  const int block = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int slice = tid >> 4;
  const int column = tid & 15;
  const LayerTile tile(weights, group_count, column, block);
  const int sb0 = slice & ~1;
  const int v4_lo = (32 * sb0 + 16 * (slice & 1)) >> 2;
  const std::size_t width4 = static_cast<std::size_t>(group_count) * 64;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  float acc[Rows] = {};
  for (int g = 0; g < group_count; ++g) {
    for (int idx = tid; idx < Rows * 64; idx += 128) {
      const int r = idx >> 6;
      const int c4 = idx & 63;
      sx[r][c4] = x4[static_cast<std::size_t>(r) * width4 +
                     static_cast<std::size_t>(g) * 64 + c4];
    }
    const auto hdr = tile.Header(g);
    unsigned char sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
    gufo_kernels::GetQKScaleMin(sb0, hdr.scales, sc0, mn0);
    gufo_kernels::GetQKScaleMin(sb0 + 1, hdr.scales, sc1, mn1);
    const float d0 = float(hdr.d) * float(sc0);
    const float m0 = float(hdr.dmin) * float(mn0);
    const float d1 = float(hdr.d) * float(sc1);
    const float m1 = float(hdr.dmin) * float(mn1);
    const uint4 code = tile.Codes(g, slice);
    const unsigned words[4] = {code.x, code.y, code.z, code.w};
    __syncthreads();
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const unsigned pack = words[w];
      const float wl0 = float((pack >> 0) & 0xfU) * d0 - m0;
      const float wh0 = float((pack >> 4) & 0xfU) * d1 - m1;
      const float wl1 = float((pack >> 8) & 0xfU) * d0 - m0;
      const float wh1 = float((pack >> 12) & 0xfU) * d1 - m1;
      const float wl2 = float((pack >> 16) & 0xfU) * d0 - m0;
      const float wh2 = float((pack >> 20) & 0xfU) * d1 - m1;
      const float wl3 = float((pack >> 24) & 0xfU) * d0 - m0;
      const float wh3 = float((pack >> 28) & 0xfU) * d1 - m1;
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
        const float4 al = sx[r][v4_lo + w];
        const float4 ah = sx[r][v4_lo + 8 + w];
        acc[r] += wl0 * al.x + wh0 * ah.x + wl1 * al.y + wh1 * ah.y +
                  wl2 * al.z + wh2 * ah.z + wl3 * al.w + wh3 * ah.w;
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    float s = acc[r] + __shfl_xor(acc[r], 16);
    if (lane < kChannels)
      partial[wave][r][column] = s;
  }
  __syncthreads();
  if (tid < kChannels) {
#pragma unroll
    for (int r = 0; r < Rows; ++r)
      y[static_cast<std::size_t>(r) * m + block * kChannels + column] =
          partial[0][r][column] + partial[1][r][column] +
          partial[2][r][column] + partial[3][r][column];
  }
}

// Phase 9B/14B: the lossless multi-row product. One block covers 16 *
// RowTiles activation rows and 16 * NTiles output columns with four waves;
// each wave owns (NTiles / 4) 16-column tiles and every 16-row fragment.
// One 64-value chunk (four 16-value sub-blocks of one 256-weight group) is
// decoded into the LDS tiles once, so the matrix is read once per 16 *
// RowTiles rows; NTiles = 8 shares one aTile across 128 output channels,
// halving grid.x and the aTile reloads. Phase 14B hoists the decode: the
// outer loop runs one 256-weight group at a time, loads the verbatim
// Q4KHeader once per thread per group (the pre-14B body reloaded it per
// 64-value chunk) and unpacks the (scale, minimum) pairs it decodes from
// it once, rounding the 32 decoded weights of a task straight into
// binary16 pairs with __floats2half2_rn. The weights dequantize per
// nibble (nibble * scale - minimum, one FP32 multiply-add then a round)
// and the activations round to binary16 for the cores while the
// accumulation stays FP32, so the product tracks the FP32 reference
// within FP16 rounding instead of bit for bit -- the Q4_0WmmaKernel
// contract, with the coalesced tile exact (scale, minimum) pairs instead
// of INT8 activations. AtomicOut adds the Split-K group split (the host
// zeroes y first).
template<unsigned RowTiles, unsigned NTiles = 4, bool AtomicOut = false>
__global__ __launch_bounds__(128) void Q4KCoalescedWmmaKernel(
    const Q4* __restrict__ weights, const float* __restrict__ x,
    float* __restrict__ y, std::size_t m, std::size_t groups,
    std::size_t rows, std::size_t group_step = 0) {
  constexpr unsigned kWidth = 16 * NTiles;  // output columns per block
  constexpr unsigned kCTiles = NTiles / 4;  // 16-column tiles per wave
  constexpr unsigned kTasks = kWidth / 64;  // decode tasks per thread
  // 34 halves2 per row keep the fragment loads clear of LDS bank
  // conflicts, as in the Q4_0 kernel and the attention tiles above.
  __shared__ __half2 aTile[16 * RowTiles][34];
  __shared__ __half2 bTile[NTiles][16][34];
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31;
  const unsigned wave = tid >> 5;
  const unsigned n = lane & 15;
  const unsigned halfId = lane >> 4;
  const std::size_t row0 = std::size_t(blockIdx.y) * (16 * RowTiles);
  const std::size_t col0 = std::size_t(blockIdx.x) * kWidth;
  const std::size_t lastRow =
      rows - 1 < row0 + 16 * RowTiles - 1 ? rows - 1 : row0 + 16 * RowTiles - 1;
  const std::size_t lastCol =
      m - 1 < col0 + kWidth - 1 ? m - 1 : col0 + kWidth - 1;
  const std::size_t width = groups * 256;
  const std::size_t g_start =
      AtomicOut ? std::size_t(blockIdx.z) * group_step : 0;
  const std::size_t g_end =
      AtomicOut ? (g_start + group_step < groups ? g_start + group_step : groups)
                : groups;
  f32x8 acc[RowTiles][kCTiles];
#pragma unroll
  for (unsigned rt = 0; rt < RowTiles; ++rt)
#pragma unroll
    for (unsigned ct = 0; ct < kCTiles; ++ct)
#pragma unroll
      for (unsigned j = 0; j < 8; ++j)
        acc[rt][ct][j] = 0.F;
  // One 64-value chunk: the sub-blocks 4r..4r+3 of group g (r = chunk & 3)
  // live in code packets 2r and 2r+1. Task k of this thread decodes output
  // row col0 + ((tid + 128k) mod kWidth) of the chunk: h = 0 takes the
  // even sub-block pair low nibbles, h = 1 the odd pair high nibbles, both
  // from the same (scale, minimum) pair 2r + h of the verbatim header.
  // NTiles = 4 gives one task per thread (half h = tid >> 6); NTiles = 8
  // gives two tasks that share one column and differ only in h.
  const std::size_t dcol = col0 + (tid & (kWidth - 1));
  const std::size_t dsrc = dcol < m ? dcol : lastCol;
  const LayerTile tile(weights, static_cast<int>(groups),
                       static_cast<int>(dsrc % 16),
                       static_cast<int>(dsrc / 16));
  for (std::size_t g = g_start; g < g_end; ++g) {
    const auto hdr = tile.Header(static_cast<int>(g));
    const float hd = float(hdr.d);
    const float hmin = float(hdr.dmin);
    // The pairs this thread decodes, unpacked once per group: NTiles = 4
    // fixes half h = tid >> 6 and needs the four pairs 2r + h; NTiles = 8
    // decodes both halves and unpacks all eight.
    float scale[kTasks == 1 ? 4 : 8];
    float offset[kTasks == 1 ? 4 : 8];
    if constexpr (kTasks == 1) {
      const unsigned h = tid >> 6;
#pragma unroll
      for (unsigned rr = 0; rr < 4; ++rr) {
        unsigned char sc = 0, mn = 0;
        gufo_kernels::GetQKScaleMin(2 * rr + h, hdr.scales, sc, mn);
        scale[rr] = hd * float(sc);
        offset[rr] = hmin * float(mn);
      }
    } else {
#pragma unroll
      for (unsigned s = 0; s < 8; ++s) {
        unsigned char sc = 0, mn = 0;
        gufo_kernels::GetQKScaleMin(s, hdr.scales, sc, mn);
        scale[s] = hd * float(sc);
        offset[s] = hmin * float(mn);
      }
    }
    for (unsigned r = 0; r < 4; ++r) {
      const std::size_t base = (g * 4 + r) * 64;
#pragma unroll 4
      for (unsigned h = tid; h < 16 * RowTiles * 32; h += 128) {
        const unsigned row = h >> 5;
        const unsigned c2 = h & 31;
        const std::size_t src = row0 + row < rows ? row0 + row : lastRow;
        const float2 pair =
            reinterpret_cast<const float2*>(x + src * width + base)[c2];
        aTile[row][c2] = __floats2half2_rn(pair.x, pair.y);
      }
#pragma unroll
      for (unsigned task = 0; task < kTasks; ++task) {
        const unsigned t = tid + task * 128;
        const unsigned wrow = t & (kWidth - 1);
        const unsigned h = t / kWidth;
        const uint4 p0 =
            tile.Codes(static_cast<int>(g), static_cast<int>(2 * r));
        const uint4 p1 =
            tile.Codes(static_cast<int>(g), static_cast<int>(2 * r + 1));
        const float sc = kTasks == 1 ? scale[r] : scale[2 * r + h];
        const float of = kTasks == 1 ? offset[r] : offset[2 * r + h];
        const unsigned sh = 4u * h;
        const unsigned words0[4] = {p0.x, p0.y, p0.z, p0.w};
        const unsigned words1[4] = {p1.x, p1.y, p1.z, p1.w};
        __half2* dst = &bTile[wrow >> 4][wrow & 15][h * 16];
#pragma unroll
        for (unsigned c2 = 0; c2 < 8; ++c2) {
          const unsigned t0 = 2 * c2, t1 = 2 * c2 + 1;
          dst[c2] = __floats2half2_rn(
              float((words0[t0 / 4] >> (8 * (t0 % 4) + sh)) & 0xfU) * sc -
                  of,
              float((words0[t1 / 4] >> (8 * (t1 % 4) + sh)) & 0xfU) * sc -
                  of);
          dst[8 + c2] = __floats2half2_rn(
              float((words1[t0 / 4] >> (8 * (t0 % 4) + sh)) & 0xfU) * sc -
                  of,
              float((words1[t1 / 4] >> (8 * (t1 % 4) + sh)) & 0xfU) * sc -
                  of);
        }
      }
      __syncthreads();
      for (unsigned kt = 0; kt < 4; ++kt) {
#pragma unroll
        for (unsigned ct = 0; ct < kCTiles; ++ct) {
          const f16x16 b =
              CoalescedWmmaRow(&bTile[wave * kCTiles + ct][n][kt * 8]);
#pragma unroll
          for (unsigned rt = 0; rt < RowTiles; ++rt) {
            const f16x16 a =
                CoalescedWmmaRow(&aTile[rt * 16 + n][kt * 8]);
            acc[rt][ct] =
                __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[rt][ct]);
          }
        }
      }
      __syncthreads();
    }
  }
#pragma unroll
  for (unsigned ct = 0; ct < kCTiles; ++ct) {
    const std::size_t col = col0 + (wave * kCTiles + ct) * 16 + n;
    if (col >= m)
      continue;
#pragma unroll
    for (unsigned rt = 0; rt < RowTiles; ++rt)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const std::size_t row = row0 + rt * 16 + 2 * i + halfId;
        if (row < rows) {
          if constexpr (AtomicOut)
            atomicAdd(&y[row * m + col], acc[rt][ct][i]);
          else
            y[row * m + col] = acc[rt][ct][i];
        }
      }
  }
}


// Phase 15D: the fused FFN gate+up+SwiGLU product over two kCoalescedQ4K
// tiles. Splits = 1 by design: no host zeroing and no atomicAdd. One
// launch per (row tile, column tile) decodes the gate and up Q4 tiles of
// the same 64-value chunk into the two LDS halves around a single aTile
// load, runs both WMMA accumulations and writes silu(gate) * up straight
// into the output, so the mlp_gate / mlp_up round trips and the separate
// SwiGLU launch disappear. The decode and the accumulation order per
// output element match Q4KCoalescedWmmaKernel exactly (groups in order,
// four 64-value chunks, four 16-value WMMA steps), so a Splits = 1
// CoalescedMatmul pair plus SwiGlu agrees to the FP32 rounding of the
// product alone. The two bTile halves cost 2 * NTiles * 16 * 34 binary16
// pairs: 19.58 KB at NTiles = 4 (two to three blocks per SIMD) and
// 36.1 KiB at NTiles = 8 (one block per SIMD inside the 64 KB LDS).
template<unsigned RowTiles, unsigned NTiles = 4>
__global__ __launch_bounds__(128) void Q4KCoalescedSwiGluKernel(
    const Q4* __restrict__ gate_w, const Q4* __restrict__ up_w,
    const float* __restrict__ x, float* __restrict__ out, std::size_t m,
    std::size_t groups, std::size_t rows) {
  constexpr unsigned kWidth = 16 * NTiles;  // output columns per block
  constexpr unsigned kCTiles = NTiles / 4;  // 16-column tiles per wave
  constexpr unsigned kTasks = kWidth / 64;  // decode tasks per thread
  __shared__ __half2 aTile[16 * RowTiles][34];
  __shared__ __half2 bTile[2][NTiles][16][34];
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31;
  const unsigned wave = tid >> 5;
  const unsigned n = lane & 15;
  const unsigned halfId = lane >> 4;
  const std::size_t row0 = std::size_t(blockIdx.y) * (16 * RowTiles);
  const std::size_t col0 = std::size_t(blockIdx.x) * kWidth;
  const std::size_t lastRow =
      rows - 1 < row0 + 16 * RowTiles - 1 ? rows - 1 : row0 + 16 * RowTiles - 1;
  const std::size_t lastCol =
      m - 1 < col0 + kWidth - 1 ? m - 1 : col0 + kWidth - 1;
  const std::size_t width = groups * 256;
  f32x8 acc_gate[RowTiles][kCTiles];
  f32x8 acc_up[RowTiles][kCTiles];
#pragma unroll
  for (unsigned rt = 0; rt < RowTiles; ++rt)
#pragma unroll
    for (unsigned ct = 0; ct < kCTiles; ++ct)
#pragma unroll
      for (unsigned j = 0; j < 8; ++j) {
        acc_gate[rt][ct][j] = 0.F;
        acc_up[rt][ct][j] = 0.F;
      }
  // The same task decomposition as Q4KCoalescedWmmaKernel, executed once
  // per weight matrix: task k of this thread decodes output row
  // col0 + ((tid + 128k) mod kWidth) of the chunk from both verbatim
  // headers, the gate half into bTile[0] and the up half into bTile[1].
  const std::size_t dcol = col0 + (tid & (kWidth - 1));
  const std::size_t dsrc = dcol < m ? dcol : lastCol;
  const LayerTile gate_tile(gate_w, static_cast<int>(groups),
                            static_cast<int>(dsrc % 16),
                            static_cast<int>(dsrc / 16));
  const LayerTile up_tile(up_w, static_cast<int>(groups),
                          static_cast<int>(dsrc % 16),
                          static_cast<int>(dsrc / 16));
  for (std::size_t g = 0; g < groups; ++g) {
    const auto gate_hdr = gate_tile.Header(static_cast<int>(g));
    const auto up_hdr = up_tile.Header(static_cast<int>(g));
    const float gate_hd = float(gate_hdr.d);
    const float gate_hmin = float(gate_hdr.dmin);
    const float up_hd = float(up_hdr.d);
    const float up_hmin = float(up_hdr.dmin);
    // The pairs this thread decodes, unpacked once per group for both
    // matrices (the kTasks == 1 half fix and the eight-pair unpack as in
    // the single-matrix kernel).
    float gate_scale[kTasks == 1 ? 4 : 8];
    float gate_offset[kTasks == 1 ? 4 : 8];
    float up_scale[kTasks == 1 ? 4 : 8];
    float up_offset[kTasks == 1 ? 4 : 8];
    if constexpr (kTasks == 1) {
      const unsigned h = tid >> 6;
#pragma unroll
      for (unsigned rr = 0; rr < 4; ++rr) {
        unsigned char sc = 0, mn = 0;
        gufo_kernels::GetQKScaleMin(2 * rr + h, gate_hdr.scales, sc, mn);
        gate_scale[rr] = gate_hd * float(sc);
        gate_offset[rr] = gate_hmin * float(mn);
        gufo_kernels::GetQKScaleMin(2 * rr + h, up_hdr.scales, sc, mn);
        up_scale[rr] = up_hd * float(sc);
        up_offset[rr] = up_hmin * float(mn);
      }
    } else {
#pragma unroll
      for (unsigned s = 0; s < 8; ++s) {
        unsigned char sc = 0, mn = 0;
        gufo_kernels::GetQKScaleMin(s, gate_hdr.scales, sc, mn);
        gate_scale[s] = gate_hd * float(sc);
        gate_offset[s] = gate_hmin * float(mn);
        gufo_kernels::GetQKScaleMin(s, up_hdr.scales, sc, mn);
        up_scale[s] = up_hd * float(sc);
        up_offset[s] = up_hmin * float(mn);
      }
    }
    for (unsigned r = 0; r < 4; ++r) {
      const std::size_t base = (g * 4 + r) * 64;
#pragma unroll 4
      for (unsigned h = tid; h < 16 * RowTiles * 32; h += 128) {
        const unsigned row = h >> 5;
        const unsigned c2 = h & 31;
        const std::size_t src = row0 + row < rows ? row0 + row : lastRow;
        const float2 pair =
            reinterpret_cast<const float2*>(x + src * width + base)[c2];
        aTile[row][c2] = __floats2half2_rn(pair.x, pair.y);
      }
#pragma unroll
      for (unsigned task = 0; task < kTasks; ++task) {
        const unsigned t = tid + task * 128;
        const unsigned wrow = t & (kWidth - 1);
        const unsigned h = t / kWidth;
        const uint4 gate_p0 =
            gate_tile.Codes(static_cast<int>(g), static_cast<int>(2 * r));
        const uint4 gate_p1 =
            gate_tile.Codes(static_cast<int>(g), static_cast<int>(2 * r + 1));
        const uint4 up_p0 =
            up_tile.Codes(static_cast<int>(g), static_cast<int>(2 * r));
        const uint4 up_p1 =
            up_tile.Codes(static_cast<int>(g), static_cast<int>(2 * r + 1));
        const float gate_sc =
            kTasks == 1 ? gate_scale[r] : gate_scale[2 * r + h];
        const float gate_of =
            kTasks == 1 ? gate_offset[r] : gate_offset[2 * r + h];
        const float up_sc = kTasks == 1 ? up_scale[r] : up_scale[2 * r + h];
        const float up_of = kTasks == 1 ? up_offset[r] : up_offset[2 * r + h];
        const unsigned sh = 4u * h;
        const unsigned gate_words0[4] = {gate_p0.x, gate_p0.y, gate_p0.z,
                                         gate_p0.w};
        const unsigned gate_words1[4] = {gate_p1.x, gate_p1.y, gate_p1.z,
                                         gate_p1.w};
        const unsigned up_words0[4] = {up_p0.x, up_p0.y, up_p0.z, up_p0.w};
        const unsigned up_words1[4] = {up_p1.x, up_p1.y, up_p1.z, up_p1.w};
        __half2* gate_dst = &bTile[0][wrow >> 4][wrow & 15][h * 16];
        __half2* up_dst = &bTile[1][wrow >> 4][wrow & 15][h * 16];
#pragma unroll
        for (unsigned c2 = 0; c2 < 8; ++c2) {
          const unsigned t0 = 2 * c2, t1 = 2 * c2 + 1;
          gate_dst[c2] = __floats2half2_rn(
              float((gate_words0[t0 / 4] >> (8 * (t0 % 4) + sh)) & 0xfU) *
                      gate_sc -
                  gate_of,
              float((gate_words0[t1 / 4] >> (8 * (t1 % 4) + sh)) & 0xfU) *
                      gate_sc -
                  gate_of);
          gate_dst[8 + c2] = __floats2half2_rn(
              float((gate_words1[t0 / 4] >> (8 * (t0 % 4) + sh)) & 0xfU) *
                      gate_sc -
                  gate_of,
              float((gate_words1[t1 / 4] >> (8 * (t1 % 4) + sh)) & 0xfU) *
                      gate_sc -
                  gate_of);
          up_dst[c2] = __floats2half2_rn(
              float((up_words0[t0 / 4] >> (8 * (t0 % 4) + sh)) & 0xfU) *
                      up_sc -
                  up_of,
              float((up_words0[t1 / 4] >> (8 * (t1 % 4) + sh)) & 0xfU) *
                      up_sc -
                  up_of);
          up_dst[8 + c2] = __floats2half2_rn(
              float((up_words1[t0 / 4] >> (8 * (t0 % 4) + sh)) & 0xfU) *
                      up_sc -
                  up_of,
              float((up_words1[t1 / 4] >> (8 * (t1 % 4) + sh)) & 0xfU) *
                      up_sc -
                  up_of);
        }
      }
      __syncthreads();
      for (unsigned kt = 0; kt < 4; ++kt) {
#pragma unroll
        for (unsigned ct = 0; ct < kCTiles; ++ct) {
          const f16x16 gate_b =
              CoalescedWmmaRow(&bTile[0][wave * kCTiles + ct][n][kt * 8]);
          const f16x16 up_b =
              CoalescedWmmaRow(&bTile[1][wave * kCTiles + ct][n][kt * 8]);
#pragma unroll
          for (unsigned rt = 0; rt < RowTiles; ++rt) {
            const f16x16 a =
                CoalescedWmmaRow(&aTile[rt * 16 + n][kt * 8]);
            acc_gate[rt][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                a, gate_b, acc_gate[rt][ct]);
            acc_up[rt][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                a, up_b, acc_up[rt][ct]);
          }
        }
      }
      __syncthreads();
    }
  }
#pragma unroll
  for (unsigned ct = 0; ct < kCTiles; ++ct) {
    const std::size_t col = col0 + (wave * kCTiles + ct) * 16 + n;
    if (col >= m)
      continue;
#pragma unroll
    for (unsigned rt = 0; rt < RowTiles; ++rt)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const std::size_t row = row0 + rt * 16 + 2 * i + halfId;
        if (row < rows) {
          // The SwiGLU rounding of SwiGluKernel applied to the two
          // accumulators in place of the mlp_gate / mlp_up round trip.
          const float gate = acc_gate[rt][ct][i];
          out[row * m + col] =
              (gate / (1.0F + expf(-gate))) * acc_up[rt][ct][i];
        }
      }
  }
}
// Phase 14A: the coalesced Q6_K tile. Sixteen output rows and 256
// weights fill exactly sixteen stored 210-byte Q6KBlocks (3360
// bytes), so RepackCoalescedQ6K is in place with zero extra weight
// memory. Inside a (tile, group): the sixteen super-scales, the
// sixteen int8 sub-block scales per (sub16, channel) and the 6-bit
// codes split into low/high nibble packets of [slice32][word]
// [channel] -- slice32 (0..7) owns the 32 weights of sub-blocks
// 2*slice32 (low nibbles) and 2*slice32+1 (high nibbles) -- every
// field read as sixteen contiguous channels, one coalesced
// transaction each. The value of weight b of sub16 is
// float(d[ch]) * float(scales[sub16][ch]) * (q - 32) with
// q = low nibble | (high 2 bits << 4): the canonical
// DecodeQuantSub16 kQ6_K reconstruction bit for bit, so the repack
// moves bits only and rounds no float.
struct Q6CoalescedTile {
  __half d[16];                // 32 B: super-scale of channel 0..15
  std::int8_t scales[16][16];  // 256 B: [sub16 = 0..15][ch]
  std::uint32_t ql[8][4][16];  // 2048 B: [slice32][word][ch] low nibbles
  std::uint32_t qh[8][2][16];  // 1024 B: [slice32][word][ch] high 2 bits
};
static_assert(sizeof(Q6CoalescedTile) == 3360);
constexpr std::size_t kQ6KBlockBytes = 210;

// One thread per (row tile, channel, group) of a batch of at most 64
// row tiles (the host stages each batch through a temporary device
// buffer). The canonical offsets are the quant_blocks.hpp
// DecodeQuantSub16 kQ6_K ones exactly -- half = sb32 / 4, segment =
// sb32 % 4, ql_base, ql_shift, qh_shift, scale_index -- so the
// writes carry the stored bits unchanged. Consecutive channels form
// the 32-byte (d), 16-byte (scales) and 64-byte (ql, qh) transactions.
__global__ __launch_bounds__(256) void RepackQ6K(const char* __restrict__ src,
                                                 char* __restrict__ dst,
                                                 std::size_t groups,
                                                 std::size_t row_bytes,
                                                 std::size_t tile0,
                                                 std::size_t count) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const std::size_t g = i % groups;
  const std::size_t ch = (i / groups) & 15;
  const std::size_t tl = i / (groups * 16);
  const auto* blk = reinterpret_cast<const gufo_kernels::Q6KBlock*>(
      src + ((tile0 + tl) * 16 + ch) * row_bytes + g * kQ6KBlockBytes);
  // The staging buffer holds this batch's tiles only: the destination
  // index is the batch-local tile, the source index the global one.
  auto* tile = reinterpret_cast<Q6CoalescedTile*>(
      dst + (tl * groups + g) * sizeof(Q6CoalescedTile));
  tile->d[ch] = blk->d;
#pragma unroll
  for (std::size_t sub16 = 0; sub16 < 16; ++sub16) {
    const std::size_t half = sub16 >> 3;
    const std::size_t segment = (sub16 >> 1) & 3;
    tile->scales[sub16][ch] =
        blk->scales[half * 8 + segment * 2 + (sub16 & 1)];
  }
#pragma unroll
  for (std::size_t slice = 0; slice < 8; ++slice) {
    const std::size_t half = slice >> 2;
    const std::size_t segment = slice & 3;
    const std::size_t ql_base = half * 64 + ((segment & 1U) != 0U ? 32 : 0);
    const unsigned ql_shift = (segment >= 2) ? 4U : 0U;
    const unsigned qh_shift = 2U * static_cast<unsigned>(segment);
#pragma unroll
    for (std::size_t w = 0; w < 4; ++w) {
      std::uint32_t pack = 0;
#pragma unroll
      for (std::size_t j = 0; j < 4; ++j) {
        const std::size_t b = w * 4 + j;
        const std::uint32_t lo = (blk->ql[ql_base + b] >> ql_shift) & 0xFU;
        const std::uint32_t hi =
            (blk->ql[ql_base + 16 + b] >> ql_shift) & 0xFU;
        pack |= (lo | (hi << 4)) << (8 * j);
      }
      tile->ql[slice][w][ch] = pack;
    }
#pragma unroll
    for (std::size_t w = 0; w < 2; ++w) {
      std::uint32_t pack = 0;
#pragma unroll
      for (std::size_t j = 0; j < 4; ++j) {
        const std::size_t b = w * 4 + j;
        const std::uint32_t e0 = (blk->qh[half * 32 + b] >> qh_shift) & 3U;
        const std::uint32_t e1 =
            (blk->qh[half * 32 + b + 8] >> qh_shift) & 3U;
        const std::uint32_t e2 =
            (blk->qh[half * 32 + 16 + b] >> qh_shift) & 3U;
        const std::uint32_t e3 =
            (blk->qh[half * 32 + 16 + b + 8] >> qh_shift) & 3U;
        pack |= (e0 | (e1 << 2) | (e2 << 4) | (e3 << 6)) << (8 * j);
      }
      tile->qh[slice][w][ch] = pack;
    }
  }
}

// Phase 14A: the lossless single-row product over the kCoalescedQ6K
// tile. One block owns sixteen output channels; 128 threads are
// 8 slice32 x 16 channels. A thread loads its slice32's 32
// activations as eight float4, reads the four ql words, two qh words
// and two int8 scales of (slice32, channel), dequantizes all 32
// weights to FP32 ((d * scale) * (q - 32)) into an FP32 accumulator
// and the eight slices reduce through __shared__ float
// partial[8][16]. AtomicOut adds the Split-K=4 group split (the host
// zeroes y first).
template<bool AtomicOut = false>
__global__ __launch_bounds__(128) void Q6KCoalescedGemvKernel(
    const Q6CoalescedTile* __restrict__ tiles, const float* __restrict__ x,
    float* __restrict__ y, int groups, int group_step) {
  __shared__ float partial[8][16];
  const int tile = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int slice = tid >> 4;
  const int ch = tid & 15;
  const int g_begin = AtomicOut ? static_cast<int>(blockIdx.z) * group_step : 0;
  const int g_stop = g_begin + group_step < groups ? g_begin + group_step
                                                   : groups;
  const int g_end = AtomicOut ? g_stop : groups;
  float acc = 0.F;
  for (int g = g_begin; g < g_end; ++g) {
    const Q6CoalescedTile& t =
        tiles[static_cast<std::size_t>(tile) * groups + g];
    const float ds_lo = float(t.d[ch]) * float(t.scales[2 * slice][ch]);
    const float ds_hi = float(t.d[ch]) * float(t.scales[2 * slice + 1][ch]);
    const float4* x4 = reinterpret_cast<const float4*>(
        x + static_cast<std::size_t>(g) * 256 + slice * 32);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const std::uint32_t qlv = t.ql[slice][w][ch];
      const std::uint32_t qhv = t.qh[slice][w & 1][ch];
      const float4 xl = x4[w];
      const float4 xh = x4[w + 4];
      const float comp_l[4] = {xl.x, xl.y, xl.z, xl.w};
      const float comp_h[4] = {xh.x, xh.y, xh.z, xh.w};
      const unsigned shift = 2U * static_cast<unsigned>(w >> 1);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const std::uint32_t byte = (qlv >> (8 * j)) & 0xFFU;
        const std::uint32_t qh_byte = (qhv >> (8 * j)) & 0xFFU;
        const int q_lo = static_cast<int>(
                            (byte & 0xFU) | (((qh_byte >> shift) & 3U) << 4)) -
                         32;
        const int q_hi = static_cast<int>(
                            ((byte >> 4) & 0xFU) |
                            (((qh_byte >> (shift + 4)) & 3U) << 4)) -
                         32;
        acc += (ds_lo * float(q_lo)) * comp_l[j];
        acc += (ds_hi * float(q_hi)) * comp_h[j];
      }
    }
  }
  partial[slice][ch] = acc;
  __syncthreads();
  if (tid < 16) {
    float sum = 0.F;
#pragma unroll
    for (int slice_id = 0; slice_id < 8; ++slice_id)
      sum += partial[slice_id][tid];
    const std::size_t col = static_cast<std::size_t>(tile) * 16 + tid;
    if constexpr (AtomicOut)
      atomicAdd(&y[col], sum);
    else
      y[col] = sum;
  }
}

// Phase 14C: the lossless multi-row product, group-hoisted and
// N-tile templated. One block covers 16 * RowTiles activation rows and
// NTiles * 16 output channels with four waves (128 threads); each wave
// owns NTiles / 4 channel tiles of sixteen. The outer loop walks one
// 256-weight group at a time: every (wave, lane) visits its tile ONCE
// per group and loads the channel's super-scale d once, then unrolls
// the four 64-weight chunks, deriving each chunk's two int8 sub-scale
// products of its slice from the hoisted d. Per chunk the 128 threads
// round the chunk's 64 activations to binary16 in aTile while every
// (wave, lane) decodes its slice32 = 2 * r + halfId of channel
// lane & 15 -- 32 weights from that slice's ql/qh packets -- straight
// into bTile as __floats2half2_rn pairs (the Phase 14B trick: no
// scalar __float2half / __halves2half2 chain, no per-chunk tile
// revisit), then four WMMA steps run per (RowTiles, wave tile). With
// NTiles = 8 (N = 128) each wave computes two channel tiles
// (acc[RowTiles][2]) and shares one aTile load across 128 output
// channels, halving grid.x and the activation reloads. The weights
// round to binary16 once ((d * scale) * (q - 32), one FP32 product
// then one round) and the activations round to binary16 for the cores
// while the accumulation stays FP32: the Q4KCoalescedWmmaKernel
// contract. AtomicOut adds the Split-K group split (the host zeroes y
// first).
template<unsigned RowTiles, unsigned NTiles = 4, bool AtomicOut = false>
__global__ __launch_bounds__(128) void Q6KCoalescedWmmaKernel(
    const Q6CoalescedTile* __restrict__ tiles, const float* __restrict__ x,
    float* __restrict__ y, std::size_t m, std::size_t groups,
    std::size_t rows, std::size_t group_step = 0) {
  constexpr unsigned kChannels = NTiles * 16;  // outputs per block
  constexpr unsigned kWaveTiles = NTiles / 4;  // channel tiles per wave
  // 34 half2 per row keep the fragment loads clear of LDS bank
  // conflicts, as in the Q4_K coalesced kernel.
  __shared__ __half2 aTile[16 * RowTiles][34];
  __shared__ __half2 bTile[4][kWaveTiles][16][34];
  const unsigned tid = threadIdx.x;
  const unsigned wave = tid >> 5;
  const unsigned sub = tid & 31;
  const unsigned n = sub & 15;
  const unsigned halfId = sub >> 4;
  const std::size_t row0 = std::size_t(blockIdx.y) * (16 * RowTiles);
  const std::size_t col0 = std::size_t(blockIdx.x) * kChannels;
  const std::size_t lastRow =
      rows - 1 < row0 + 16 * RowTiles - 1 ? rows - 1 : row0 + 16 * RowTiles - 1;
  const std::size_t lastCol =
      m - 1 < col0 + kChannels - 1 ? m - 1 : col0 + kChannels - 1;
  const std::size_t width = groups * 256;
  const std::size_t g_start =
      AtomicOut ? std::size_t(blockIdx.z) * group_step : 0;
  const std::size_t g_end =
      AtomicOut ? (g_start + group_step < groups ? g_start + group_step : groups)
                : groups;
  f32x8 acc[RowTiles][kWaveTiles];
#pragma unroll
  for (unsigned rt = 0; rt < RowTiles; ++rt)
#pragma unroll
    for (unsigned wt = 0; wt < kWaveTiles; ++wt)
#pragma unroll
      for (unsigned j = 0; j < 8; ++j)
        acc[rt][wt][j] = 0.F;
  for (std::size_t g = g_start; g < g_end; ++g) {
    // Phase 14C group hoist: one tile visit and one super-scale d load
    // per wave tile per group, shared by all four chunk steps below
    // (the two int8 sub-scale products stay inside the chunk step so
    // the memory-bound RowTiles = 1 panel keeps its register headroom).
    const Q6CoalescedTile* tile_ptr[kWaveTiles];
    float d_hoist[kWaveTiles];
#pragma unroll
    for (unsigned wt = 0; wt < kWaveTiles; ++wt) {
      const std::size_t col = col0 + wave * (16 * kWaveTiles) + wt * 16 + n;
      const std::size_t src = col < m ? col : lastCol;
      const Q6CoalescedTile& t = tiles[(src / 16) * groups + g];
      tile_ptr[wt] = &t;
      d_hoist[wt] = float(t.d[n]);
    }
#pragma unroll
    for (unsigned r = 0; r < 4; ++r) {
      const std::size_t base = (g * 4 + r) * 64;
#pragma unroll 4
      for (unsigned h = tid; h < 16 * RowTiles * 32; h += 128) {
        const unsigned row = h >> 5;
        const unsigned c2 = h & 31;
        const std::size_t src = row0 + row < rows ? row0 + row : lastRow;
        const float2 pair =
            reinterpret_cast<const float2*>(x + src * width + base)[c2];
        aTile[row][c2] = __floats2half2_rn(pair.x, pair.y);
      }
#pragma unroll
      for (unsigned wt = 0; wt < kWaveTiles; ++wt) {
        const Q6CoalescedTile& t = *tile_ptr[wt];
        const std::size_t slice = 2 * r + halfId;
        const float s_lo = d_hoist[wt] * float(t.scales[2 * slice][n]);
        const float s_hi =
            d_hoist[wt] * float(t.scales[2 * slice + 1][n]);
        __half2* dst = &bTile[wave][wt][n][halfId * 16];
#pragma unroll
        for (unsigned w = 0; w < 4; ++w) {
          const std::uint32_t qlv = t.ql[slice][w][n];
          const std::uint32_t qhv = t.qh[slice][w & 1][n];
          const unsigned shift = 2u * (w >> 1);
#pragma unroll
          for (unsigned jj = 0; jj < 2; ++jj) {
            const unsigned j = 2 * jj;
            const std::uint32_t byte_e = (qlv >> (8 * j)) & 0xFFu;
            const std::uint32_t byte_o = (qlv >> (8 * (j + 1))) & 0xFFu;
            const std::uint32_t qhb_e = (qhv >> (8 * j)) & 0xFFu;
            const std::uint32_t qhb_o = (qhv >> (8 * (j + 1))) & 0xFFu;
            const float q_even = float(((byte_e & 0xFu) |
                                        (((qhb_e >> shift) & 3u) << 4))) -
                                 32.F;
            const float q_odd = float(((byte_o & 0xFu) |
                                       (((qhb_o >> shift) & 3u) << 4))) -
                                32.F;
            const float q_even_hi =
                float((((byte_e >> 4) & 0xFu) |
                       (((qhb_e >> (shift + 4)) & 3u) << 4))) -
                32.F;
            const float q_odd_hi =
                float((((byte_o >> 4) & 0xFu) |
                       (((qhb_o >> (shift + 4)) & 3u) << 4))) -
                32.F;
            dst[w * 2 + jj] = __floats2half2_rn(s_lo * q_even, s_lo * q_odd);
            dst[8 + w * 2 + jj] =
                __floats2half2_rn(s_hi * q_even_hi, s_hi * q_odd_hi);
          }
        }
      }
      __syncthreads();
      for (unsigned kt = 0; kt < 4; ++kt) {
#pragma unroll
        for (unsigned wt = 0; wt < kWaveTiles; ++wt) {
          const f16x16 b = CoalescedWmmaRow(&bTile[wave][wt][n][kt * 8]);
#pragma unroll
          for (unsigned rt = 0; rt < RowTiles; ++rt) {
            const f16x16 a = CoalescedWmmaRow(&aTile[rt * 16 + n][kt * 8]);
            acc[rt][wt] =
                __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[rt][wt]);
          }
        }
      }
      __syncthreads();
    }
  }
#pragma unroll
  for (unsigned wt = 0; wt < kWaveTiles; ++wt) {
    const std::size_t col = col0 + wave * (16 * kWaveTiles) + wt * 16 + n;
    if (col >= m)
      continue;
#pragma unroll
    for (unsigned rt = 0; rt < RowTiles; ++rt)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const std::size_t row = row0 + rt * 16 + 2 * i + halfId;
        if (row < rows) {
          if constexpr (AtomicOut)
            atomicAdd(&y[row * m + col], acc[rt][wt][i]);
          else
            y[row * m + col] = acc[rt][wt][i];
        }
      }
  }
}

bool SupportedMatrix(const GgufDeviceTensor& w) {
  // The drafter's feature projection is wider than the target. It uses
  // the same scan for FP32, never the W4A8 activation workspace.
  return w.data && w.type == QuantType::kQ4_K && w.rows && w.rows % 16 == 0 &&
         w.rows <= 202048 &&
         (w.cols == 4096 || w.cols == 6656 || w.cols == 19968 ||
          w.cols == 33280) &&
         w.row_bytes == w.cols / 256 * sizeof(Q4);
}

// Phase 10B: the Q4_0 DFlash-2 drafter matrices the Q4_0 tiling accepts:
// Q4_0, a whole number of groups of sixteen rows, a 4096, 6656 or
// 19968 width, and the stored 18-byte block row (cols / 32 * 18 bytes).
bool SupportedQ40Matrix(const GgufDeviceTensor& w) {
  return w.data && w.type == QuantType::kQ4_0 && w.rows && w.rows % 16 == 0 &&
         (w.cols == 4096 || w.cols == 6656 || w.cols == 19968) &&
         w.row_bytes == w.cols / 32 * 18;
}
}  // namespace

bool IsUniformCandidate(const GgufFiles& files) {
  if (files.config.train_context != gguf::kContext15)
    return false;
  try {
    RequireOfficialConfig(files.config);
  } catch (const std::invalid_argument&) {
    return false;
  }
  std::size_t matrices = 0;
  for (const auto& t : files.tensors) {
    if (IsVectorRole(t.role))
      continue;
    if (t.type != QuantType::kQ4_K)
      return false;
    ++matrices;
  }
  return matrices == 418;
}

bool IsW4A8MixedCandidate(const GgufFiles& files) {
  if (files.config.train_context != gguf::kContext15)
    return false;
  try {
    RequireOfficialConfig(files.config);
  } catch (const std::invalid_argument&) {
    return false;
  }
  // Every tensor must be one the device readers support; at least one
  // layer matrix must be Q4_K for the mixed tiling to apply. token_embd,
  // the shared output head and the norm vectors (layer -1) are never
  // repacked and stay canonical.
  bool q4_k_layer_matrix = false;
  for (const auto& t : files.tensors) {
    if (IsVectorRole(t.role)) {
      if (t.type != QuantType::kF32)
        return false;
      continue;
    }
    switch (t.type) {
      case QuantType::kF32:
      case QuantType::kQ5_K:
      case QuantType::kQ6_K:
        break;
      case QuantType::kQ4_K:
        if (t.layer >= 0)
          q4_k_layer_matrix = true;
        break;
      default:
        return false;
    }
  }
  return q4_k_layer_matrix;
}

bool HasUniformGroups(std::span<const GgufDeviceTensor> weights,
                      hipStream_t stream) {
  if (weights.empty())
    return false;
  for (const auto& w : weights)
    if (!SupportedMatrix(w) || w.layout != GgufLayout::kCanonical)
      return false;
  native::DeviceBuffer status(sizeof(int));
  auto* invalid = static_cast<int*>(status.data());
  Check(hipMemsetAsync(invalid, 0, sizeof(int), stream), "clear W4A8 status");
  for (const auto& w : weights) {
    const unsigned count = static_cast<unsigned>(w.rows * (w.cols / 256));
    CheckGroups<<<(count + 255) / 256, 256, 0, stream>>>(
        static_cast<const Q4*>(w.data), count, invalid);
    Check(hipGetLastError(), "check W4A8 groups");
  }
  int bad = 0;
  Check(
      hipMemcpyAsync(&bad, invalid, sizeof(int), hipMemcpyDeviceToHost, stream),
      "read W4A8 status");
  Check(hipStreamSynchronize(stream), "wait for W4A8 validation");
  return bad == 0;
}

void RepackLayer(void* data, const GgufDeviceTensor& w, hipStream_t stream) {
  if (!SupportedMatrix(w) || data != w.data ||
      w.layout != GgufLayout::kCanonical || w.rows > Workspace::kMaxWidth ||
      w.cols > Workspace::kMaxWidth)
    throw std::invalid_argument("Muse-Glimmer W4A8: invalid repack request");
  auto launch = [&]<int Groups>() {
    Repack<Groups><<<w.rows / kChannels, kRepackThreads, 0, stream>>>(
        static_cast<Q4*>(data));
  };
  switch (w.cols) {
    case 4096:
      launch.operator()<16>();
      break;
    case 6656:
      launch.operator()<26>();
      break;
    case 19968:
      launch.operator()<78>();
      break;
    default:
      throw std::invalid_argument("Muse-Glimmer W4A8: invalid repack width");
  }
  Check(hipGetLastError(), "tile W4A8 layer matrix");
}

void RepackMixedLayer(void* data, const GgufDeviceTensor& w,
                      hipStream_t stream) {
  if (!SupportedMatrix(w) || data != w.data ||
      w.layout != GgufLayout::kCanonical || w.rows > Workspace::kMaxWidth ||
      w.cols > Workspace::kMaxWidth)
    throw std::invalid_argument(
        "Muse-Glimmer W4A8: invalid mixed repack request");
  auto launch = [&]<int Groups>() {
    Repack<Groups, true><<<w.rows / kChannels, kRepackThreads, 0, stream>>>(
        static_cast<Q4*>(data));
  };
  switch (w.cols) {
    case 4096:
      launch.operator()<16>();
      break;
    case 6656:
      launch.operator()<26>();
      break;
    case 19968:
      launch.operator()<78>();
      break;
    default:
      throw std::invalid_argument("Muse-Glimmer W4A8: invalid repack width");
  }
  Check(hipGetLastError(), "tile mixed W4A8 layer matrix");
}

void RepackQ40Layer(void* data, const GgufDeviceTensor& w,
                    hipStream_t stream) {
  if (!SupportedQ40Matrix(w) || data != w.data ||
      w.layout != GgufLayout::kCanonical || w.rows > Workspace::kMaxWidth)
    throw std::invalid_argument(
        "Muse-Glimmer W4A8: invalid Q4_0 repack request");
  auto launch = [&]<int Groups>() {
    RepackQ40<Groups><<<w.rows / kChannels, kRepackThreads, 0, stream>>>(data);
  };
  switch (w.cols) {
    case 4096:
      launch.operator()<16>();
      break;
    case 6656:
      launch.operator()<26>();
      break;
    case 19968:
      launch.operator()<78>();
      break;
    default:
      throw std::invalid_argument("Muse-Glimmer W4A8: invalid repack width");
  }
  Check(hipGetLastError(), "tile W4A8 Q4_0 layer matrix");
}

// Phase 14B: one launch site for the routed (RowTiles, NTiles, AtomicOut)
// combination of Q4KCoalescedWmmaKernel; the routing table lives in
// CoalescedMatmul.
static void LaunchRoutedQ4KWmma(unsigned tile, unsigned ntiles, bool atomic_out,
                                const Q4* weights, const float* x, float* y,
                                std::size_t m, std::size_t groups,
                                std::size_t rows, std::size_t step,
                                const dim3& grid, hipStream_t stream) {
  const std::size_t gg = static_cast<std::size_t>(groups);
  if (tile == 1) {
    if (ntiles == 4) {
      if (atomic_out)
        Q4KCoalescedWmmaKernel<1, 4, true><<<grid, 128, 0, stream>>>(
            weights, x, y, m, gg, rows, step);
      else
        Q4KCoalescedWmmaKernel<1, 4, false><<<grid, 128, 0, stream>>>(
            weights, x, y, m, gg, rows, step);
    } else {
      if (atomic_out)
        Q4KCoalescedWmmaKernel<1, 8, true><<<grid, 128, 0, stream>>>(
            weights, x, y, m, gg, rows, step);
      else
        Q4KCoalescedWmmaKernel<1, 8, false><<<grid, 128, 0, stream>>>(
            weights, x, y, m, gg, rows, step);
    }
  } else if (tile == 2) {
    if (ntiles == 4) {
      if (atomic_out)
        Q4KCoalescedWmmaKernel<2, 4, true><<<grid, 128, 0, stream>>>(
            weights, x, y, m, gg, rows, step);
      else
        Q4KCoalescedWmmaKernel<2, 4, false><<<grid, 128, 0, stream>>>(
            weights, x, y, m, gg, rows, step);
    } else {
      if (atomic_out)
        Q4KCoalescedWmmaKernel<2, 8, true><<<grid, 128, 0, stream>>>(
            weights, x, y, m, gg, rows, step);
      else
        Q4KCoalescedWmmaKernel<2, 8, false><<<grid, 128, 0, stream>>>(
            weights, x, y, m, gg, rows, step);
    }
  } else {
    if (ntiles == 4) {
      if (atomic_out)
        Q4KCoalescedWmmaKernel<4, 4, true><<<grid, 128, 0, stream>>>(
            weights, x, y, m, gg, rows, step);
      else
        Q4KCoalescedWmmaKernel<4, 4, false><<<grid, 128, 0, stream>>>(
            weights, x, y, m, gg, rows, step);
    } else {
      if (atomic_out)
        Q4KCoalescedWmmaKernel<4, 8, true><<<grid, 128, 0, stream>>>(
            weights, x, y, m, gg, rows, step);
      else
        Q4KCoalescedWmmaKernel<4, 8, false><<<grid, 128, 0, stream>>>(
            weights, x, y, m, gg, rows, step);
    }
  }
}

// Phase 9B: the lossless coalesced product over a kCoalescedQ4K tile (the
// kW4A8Mixed tiling produced by RepackMixedLayer). One row takes the FP32
// GEMV; two and more rows the FP16-WMMA panel (one 16-row tile up to 16
// rows, two up to 32, four up to 64; wider row counts take more blocks).
// x holds rows x w.cols FP32 activations, y receives rows x w.rows FP32
// outputs. No INT8 activation quantization is involved anywhere.
void CoalescedMatmul(const GgufDeviceTensor& w, const float* x, float* y,
                     std::size_t rows, hipStream_t stream) {
  if (!rows)
    return;
  if (!w.data || !x || !y || w.type != QuantType::kQ4_K ||
      w.layout != GgufLayout::kCoalescedQ4K || !w.rows || w.rows % kChannels ||
      w.rows > 202048 || !w.cols || w.cols % 256 ||
      w.cols > Workspace::kMaxWidth ||
      w.row_bytes != w.cols / 256 * sizeof(Q4))
    throw std::invalid_argument(
        "Muse-Glimmer W4A8: invalid coalesced Q4_K product");
  const int groups = static_cast<int>(w.cols / 256);
  const int channels = static_cast<int>(w.rows);
  const auto* weights = static_cast<const Q4*>(w.data);
  // Phase 14B routing (gfx1151; best-of-three 60-400 iteration windows from
  // the Phase 14B bench; speedup of the wired route over the pre-14B
  // baseline of the plain GEMV and the N=64 Split-K=4 panel):
  //   rows=1 GEMV:   m 256 Split-K 8 1.69x | m 4096 plain 1.00x |
  //                  m 6656 Split-K 8 1.15-1.26x | m 19968 plain 1.00x
  //   rows 2-16:     m 256 N4 S8 1.56-1.69x | m 4096 N8 S8 1.25-1.39x |
  //                  m 6656 N8 S2 1.11-1.30x | m 19968 N8 S8 (rows<=6)
  //                  1.19-1.23x, N8 S4 (rows>=7) 1.09-1.19x
  //   rows 17-32:    m 256 N4 S8 4.54x | m 4096 N8 S8 1.31x |
  //                  m 6656 N8 S4 (k 4096) 1.09x, N8 S8 (k 19968) 1.36x |
  //                  m 19968 N8 S2 1.15x
  //   rows 33-64:    m 256 N4 S8 4.40x | m 4096 N8 S2 1.23x |
  //                  m 6656 N8 S1 (k 4096) 1.13x, N8 S4 (k 19968) 1.22x |
  //                  m 19968 N8 S1 1.30x
  // N8 is the 128-column group-hoisted tile, Sx the Split-K route with
  // atomic accumulation (the host zeroes y first). Shapes outside the
  // measured table keep the nearest bucket; groups < 4 stays on the plain
  // route because splitting cannot pay for itself below four groups.
  if (rows == 1) {
    std::size_t splits = 1;
    if (groups >= 4 &&
        (channels <= 512 || (channels > 5120 && channels <= 12288)))
      splits = 8;
    std::size_t step = 0, actual = 1;
    if (splits > 1) {
      step = (static_cast<std::size_t>(groups) + splits - 1) / splits;
      actual = (static_cast<std::size_t>(groups) + step - 1) / step;
    }
    if (actual > 1) {
      Check(hipMemsetAsync(
                y, 0, static_cast<std::size_t>(channels) * sizeof(float),
                stream),
            "zero coalesced Q4_K GEMV output");
      Q4KCoalescedGemvKernel<true>
          <<<dim3(static_cast<unsigned>(channels / kChannels), 1,
                  static_cast<unsigned>(actual)),
             128, 0, stream>>>(weights, x, y, groups, step);
    } else {
      Q4KCoalescedGemvKernel<false><<<channels / kChannels, 128, 0, stream>>>(
          weights, x, y, groups);
    }
    Check(hipGetLastError(), "coalesced Q4_K GEMV");
    return;
  }
  const std::size_t tile = rows <= 16 ? 1 : (rows <= 32 ? 2 : 4);
  unsigned ntiles = 8, splits = 1;
  if (channels <= 512) {
    ntiles = 4;
    splits = 8;
  } else if (channels <= 5120) {
    splits = tile == 4 ? 2 : 8;
  } else if (channels <= 12288) {
    const bool narrow_k = groups <= 20;
    splits = tile == 1   ? 2
             : tile == 2 ? (narrow_k ? 4 : 8)
                         : (narrow_k ? 1 : 4);
  } else {
    splits = tile == 1 ? (rows <= 6 ? 8 : 4) : (tile == 2 ? 2 : 1);
  }
  if (groups < 4)
    splits = 1;
  std::size_t step = 0, actual = 1;
  if (splits > 1) {
    step = (static_cast<std::size_t>(groups) + splits - 1) / splits;
    actual = (static_cast<std::size_t>(groups) + step - 1) / step;
    if (actual > 1)
      Check(hipMemsetAsync(y, 0,
                           rows * static_cast<std::size_t>(channels) *
                                   sizeof(float),
                           stream),
            "zero coalesced Q4_K output");
  }
  const dim3 grid(
      static_cast<unsigned>((static_cast<std::size_t>(channels) +
                             16 * ntiles - 1) /
                            (16 * ntiles)),
      static_cast<unsigned>((rows + 16 * tile - 1) / (16 * tile)),
      static_cast<unsigned>(actual));
  LaunchRoutedQ4KWmma(static_cast<unsigned>(tile), ntiles, actual > 1, weights,
                      x, y, static_cast<std::size_t>(channels),
                      static_cast<std::size_t>(groups), rows, step, grid,
                      stream);
  Check(hipGetLastError(), "coalesced Q4_K WMMA projection");
}



// Phase 15D: the fused FFN gate+up+SwiGLU product over two kCoalescedQ4K
// tiles (Q4KCoalescedSwiGluKernel, Splits = 1: no host zeroing, no
// atomics, one launch instead of two products plus SwiGLU). x holds
// rows x gate.cols FP32 activations; out receives the rows x gate.rows
// silu(gate) * up product. The row-tile and NTiles routing mirrors
// CoalescedMatmul's measured table (the 128-column tile above 512
// channels, the 64-column tile below); rows == 1 stays on the GEMV route.
void CoalescedQ4KSwiGlu(const GgufDeviceTensor& gate,
                        const GgufDeviceTensor& up, const float* x,
                        float* out, std::size_t rows, hipStream_t stream) {
  if (!rows)
    return;
  bool valid = x && out;
  for (const GgufDeviceTensor* w : {&gate, &up})
    valid = valid && w->data && w->type == QuantType::kQ4_K &&
            w->layout == GgufLayout::kCoalescedQ4K && w->rows &&
            w->rows % kChannels == 0 && w->rows <= 202048 && w->cols &&
            w->cols % 256 == 0 && w->cols <= Workspace::kMaxWidth &&
            w->row_bytes == w->cols / 256 * sizeof(Q4);
  valid = valid && gate.rows == up.rows && gate.cols == up.cols;
  if (!valid)
    throw std::invalid_argument(
        "Muse-Glimmer W4A8: invalid fused coalesced Q4_K SwiGLU product");
  const int groups = static_cast<int>(gate.cols / 256);
  const int channels = static_cast<int>(gate.rows);
  const auto* gate_w = static_cast<const Q4*>(gate.data);
  const auto* up_w = static_cast<const Q4*>(up.data);
  const std::size_t tile = rows <= 16 ? 1 : (rows <= 32 ? 2 : 4);
  const unsigned ntiles = channels > 512 ? 8 : 4;
  const dim3 grid(
      static_cast<unsigned>((static_cast<std::size_t>(channels) +
                             16 * ntiles - 1) /
                            (16 * ntiles)),
      static_cast<unsigned>((rows + 16 * tile - 1) / (16 * tile)), 1);
  if (tile == 1) {
    if (ntiles == 4)
      Q4KCoalescedSwiGluKernel<1, 4>
          <<<grid, 128, 0, stream>>>(gate_w, up_w, x, out,
                                     static_cast<std::size_t>(channels),
                                     static_cast<std::size_t>(groups), rows);
    else
      Q4KCoalescedSwiGluKernel<1, 8>
          <<<grid, 128, 0, stream>>>(gate_w, up_w, x, out,
                                     static_cast<std::size_t>(channels),
                                     static_cast<std::size_t>(groups), rows);
  } else if (tile == 2) {
    if (ntiles == 4)
      Q4KCoalescedSwiGluKernel<2, 4>
          <<<grid, 128, 0, stream>>>(gate_w, up_w, x, out,
                                     static_cast<std::size_t>(channels),
                                     static_cast<std::size_t>(groups), rows);
    else
      Q4KCoalescedSwiGluKernel<2, 8>
          <<<grid, 128, 0, stream>>>(gate_w, up_w, x, out,
                                     static_cast<std::size_t>(channels),
                                     static_cast<std::size_t>(groups), rows);
  } else {
    if (ntiles == 4)
      Q4KCoalescedSwiGluKernel<4, 4>
          <<<grid, 128, 0, stream>>>(gate_w, up_w, x, out,
                                     static_cast<std::size_t>(channels),
                                     static_cast<std::size_t>(groups), rows);
    else
      Q4KCoalescedSwiGluKernel<4, 8>
          <<<grid, 128, 0, stream>>>(gate_w, up_w, x, out,
                                     static_cast<std::size_t>(channels),
                                     static_cast<std::size_t>(groups), rows);
  }
  Check(hipGetLastError(), "fused coalesced Q4_K SwiGLU projection");
}
// Phase 14A: the coalesced Q6_K repack. Batches of 64 row tiles fill
// one temporary device buffer (at most 64 * groups * 3360 bytes,
// 17 MB at k = 19968) that is copied back into the original
// allocation batch by batch; one trailing stream sync makes the
// buffer safe to release. Bit moves only -- no float rounds.
void RepackCoalescedQ6K(void* data, const GgufDeviceTensor& w,
                        hipStream_t stream) {
  if (!w.data || data != w.data || w.type != QuantType::kQ6_K ||
      w.layout != GgufLayout::kCanonical || !w.rows || w.rows % 16 ||
      !w.cols || w.cols % 256 ||
      w.row_bytes != w.cols / 256 * kQ6KBlockBytes)
    throw std::invalid_argument(
        "Muse-Glimmer W4A8: invalid coalesced Q6_K repack request");
  const std::size_t groups = w.cols / 256;
  const std::size_t tiles = w.rows / 16;
  constexpr std::size_t kBatchTiles = 64;
  native::DeviceBuffer scratch(kBatchTiles * groups * sizeof(Q6CoalescedTile));
  for (std::size_t t0 = 0; t0 < tiles; t0 += kBatchTiles) {
    const std::size_t n = tiles - t0 < kBatchTiles ? tiles - t0 : kBatchTiles;
    const std::size_t count = n * 16 * groups;
    RepackQ6K<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
        static_cast<const char*>(w.data),
        static_cast<char*>(scratch.data()), groups, w.row_bytes, t0, count);
    Check(hipGetLastError(), "repack coalesced Q6_K tile");
    Check(
        hipMemcpyAsync(static_cast<char*>(data) + t0 * groups *
                                               sizeof(Q6CoalescedTile),
                       scratch.data(), n * groups * sizeof(Q6CoalescedTile),
                       hipMemcpyDeviceToDevice, stream),
        "copy back coalesced Q6_K tile");
  }
  Check(hipStreamSynchronize(stream), "wait for coalesced Q6_K repack");
}

// Phase 14C: the lossless product over a kCoalescedQ6K tile. One row
// takes the FP32 GEMV -- Split-K scales with the tile count (eight
// splits on matrices of up to sixty-four tiles, four up to four
// thousand ninety-six, plain beyond, where the device is already full
// and the memset plus atomics would not pay); two and more rows take
// the FP16-WMMA panel through LaunchRoutedQ6KWmma, which picks the
// measured (N-tile, Split-K) combination per regime. x holds rows x
// w.cols FP32 activations, y receives rows x w.rows FP32 outputs.
//
// Phase 14C measurements on gfx1151 (median ms/call and weight-matrix
// GB/s; "before" = the pre-14C CoalescedQ6KMatmul, median of two
// runs; "after" = the routed 14C panel, median of three, the
// production entry timed both before and after the variant sweep with
// the min kept so the measurement order cannot inflate it; every
// launch parity-checked against the exact FP32 reference):
//
//   attn_v  m=256 k=6656 (1.4 MB of weights)
//   rows  before               after (route)
//     1    0.0095 ms  146.5 GB/s    0.0072 ms  194.7 GB/s  gemv-S8   1.32x
//     2    0.0244 ms   57.3 GB/s    0.0171 ms   81.8 GB/s  N4-S8     1.43x
//     4    0.0250 ms   55.9 GB/s    0.0173 ms   80.6 GB/s  N4-S8     1.44x
//     6    0.0267 ms   52.4 GB/s    0.0181 ms   77.2 GB/s  N4-S8     1.47x
//     9    0.0288 ms   48.5 GB/s    0.0196 ms   71.2 GB/s  N4-S8     1.47x
//    15    0.0314 ms   44.5 GB/s    0.0213 ms   65.7 GB/s  N4-S8     1.48x
//    16    0.0316 ms   44.3 GB/s    0.0214 ms   65.3 GB/s  N4-S8     1.48x
//    32    0.1112 ms   12.6 GB/s    0.0255 ms   54.8 GB/s  N4-S8     4.36x
//    64    0.1754 ms    8.0 GB/s    0.0407 ms   34.4 GB/s  N4-S8     4.31x
//
//   ffn_down  m=6656 k=19968 (109.0 MB of weights)
//     1    0.5196 ms  209.8 GB/s    0.4966 ms  219.5 GB/s  gemv-S4   1.05x
//     2    0.6159 ms  177.0 GB/s    0.5611 ms  194.3 GB/s  N4-S8     1.10x
//     4    0.6503 ms  167.6 GB/s    0.5632 ms  193.6 GB/s  N4-S8     1.15x
//     6    0.6455 ms  168.9 GB/s    0.5655 ms  192.8 GB/s  N4-S8     1.14x
//     9    0.6607 ms  165.0 GB/s    0.5756 ms  189.4 GB/s  N4-S8     1.15x
//    15    0.6568 ms  166.0 GB/s    0.5820 ms  187.3 GB/s  N4-S8     1.13x
//    16    0.6345 ms  171.8 GB/s    0.5835 ms  186.9 GB/s  N4-S8     1.09x
//    32    1.0179 ms  107.1 GB/s    0.6529 ms  167.0 GB/s  N4-S8     1.56x
//    64    1.3901 ms   78.4 GB/s    0.9854 ms  110.6 GB/s  N4-S4     1.41x
//
//   output.weight  m=202048 k=6656 (1103.2 MB of weights)
//     1    4.8990 ms  225.2 GB/s    4.8821 ms  226.0 GB/s  gemv-S1   1.00x
//     2    5.2187 ms  211.4 GB/s    5.2328 ms  210.8 GB/s  N8-S1     1.00x
//     4    5.2413 ms  210.5 GB/s    5.2494 ms  210.2 GB/s  N8-S1     1.00x
//     6    5.3126 ms  207.7 GB/s    5.3123 ms  207.7 GB/s  N8-S1     1.00x
//     9    5.4062 ms  204.1 GB/s    5.3635 ms  205.7 GB/s  N8-S1     1.01x
//    15    5.4555 ms  202.2 GB/s    5.4561 ms  202.2 GB/s  N8-S1     1.00x
//    16    5.4669 ms  201.8 GB/s    5.4734 ms  201.6 GB/s  N8-S1     1.00x
//    32    6.1966 ms  178.0 GB/s    5.7121 ms  193.1 GB/s  N8-S1     1.08x
//    64   10.2068 ms  108.1 GB/s    9.6146 ms  114.7 GB/s  N4-S1     1.06x
//
// The wide head at rows 2..16 is a statistical tie with the pre-14C
// panel (every combination sits within the +/-0.8% run-to-run
// spread); N8-S1 is the fastest 14C combination at every one of those
// row counts and halves grid.x and the activation reloads, so it
// stays. gemv-S4 and gemv-S8 tie at m=6656 (0.1%); the four-split
// keeps the Phase 14A precedent and halves the atomic traffic. Every
// other routed combination is strictly faster than the pre-14C route.

// One (RowTiles, NTiles, atomic) launch of the Phase 14C WMMA panel.
template<unsigned RowTiles, unsigned NTiles>
static void LaunchQ6KWmmaPanel(bool atomic_out, std::size_t group_step,
                               const dim3& grid,
                               const Q6CoalescedTile* weights, const float* x,
                               float* y, std::size_t m, std::size_t groups,
                               std::size_t rows, hipStream_t stream) {
  if (atomic_out)
    Q6KCoalescedWmmaKernel<RowTiles, NTiles, true>
        <<<grid, 128, 0, stream>>>(weights, x, y, m, groups, rows,
                                   group_step);
  else
    Q6KCoalescedWmmaKernel<RowTiles, NTiles, false>
        <<<grid, 128, 0, stream>>>(weights, x, y, m, groups, rows, 0);
}

// Phase 14C: the routed multi-row launch. RowTiles keeps the Phase 14A
// sixteen-row steps (one, two or four per block); the N-tile width and
// the Split-K group split come from the measured regimes above: the
// narrow matrices are launch-bound and take the eight-way split on
// N=64, the mid matrices split to row 32 and take four splits beyond,
// and the wide output head never splits (its y memset would cost more
// than the split saves) but runs N=128 through row 32, where sharing
// one aTile load across 128 output channels pays, and N=64 beyond,
// where the doubled bTile would cost occupancy at RowTiles=4.
static void LaunchRoutedQ6KWmma(const Q6CoalescedTile* weights, const float* x,
                                float* y, std::size_t m, std::size_t groups,
                                std::size_t rows, hipStream_t stream) {
  const std::size_t tile = rows <= 16 ? 1 : (rows <= 32 ? 2 : 4);
  unsigned ntiles = 4;
  std::size_t splits = 1;
  if (m <= 1024) {
    splits = 8;
  } else if (m <= 6656) {
    splits = rows <= 32 ? 8 : 4;
  } else {
    ntiles = rows <= 32 ? 8 : 4;
  }
  const std::size_t step = splits > 1 ? (groups + splits - 1) / splits : 0;
  const std::size_t grid_z = splits > 1 ? (groups + step - 1) / step : 1;
  if (splits > 1)
    Check(hipMemsetAsync(y, 0, rows * m * sizeof(float), stream),
          "zero coalesced Q6_K output");
  const dim3 grid(
      static_cast<unsigned>((m + ntiles * 16 - 1) / (ntiles * 16)),
      static_cast<unsigned>((rows + 16 * tile - 1) / (16 * tile)),
      static_cast<unsigned>(grid_z));
  const bool atomic_out = splits > 1;
  if (tile == 1) {
    if (ntiles == 4)
      LaunchQ6KWmmaPanel<1, 4>(atomic_out, step, grid, weights, x, y, m,
                               groups, rows, stream);
    else
      LaunchQ6KWmmaPanel<1, 8>(atomic_out, step, grid, weights, x, y, m,
                               groups, rows, stream);
  } else if (tile == 2) {
    if (ntiles == 4)
      LaunchQ6KWmmaPanel<2, 4>(atomic_out, step, grid, weights, x, y, m,
                               groups, rows, stream);
    else
      LaunchQ6KWmmaPanel<2, 8>(atomic_out, step, grid, weights, x, y, m,
                               groups, rows, stream);
  } else {
    if (ntiles == 4)
      LaunchQ6KWmmaPanel<4, 4>(atomic_out, step, grid, weights, x, y, m,
                               groups, rows, stream);
    else
      LaunchQ6KWmmaPanel<4, 8>(atomic_out, step, grid, weights, x, y, m,
                               groups, rows, stream);
  }
  Check(hipGetLastError(), "coalesced Q6_K WMMA projection");
}

void CoalescedQ6KMatmul(const GgufDeviceTensor& w, const float* x, float* y,
                        std::size_t rows, hipStream_t stream) {
  if (!rows)
    return;
  if (!w.data || !x || !y || w.type != QuantType::kQ6_K ||
      w.layout != GgufLayout::kCoalescedQ6K || !w.rows || w.rows % 16 ||
      !w.cols || w.cols % 256 ||
      w.row_bytes != w.cols / 256 * kQ6KBlockBytes)
    throw std::invalid_argument(
        "Muse-Glimmer W4A8: invalid coalesced Q6_K product");
  const int groups = static_cast<int>(w.cols / 256);
  const std::size_t tiles = w.rows / 16;
  const auto* weights = static_cast<const Q6CoalescedTile*>(w.data);
  // Phase 14C: the single-row GEMV ladder. Sixteen tiles or fewer
  // (m <= 1024, the attn_v regime) take the eight-way split -- 0.0068
  // ms against 0.0082 plain at m=256 -- and matrices of up to four
  // thousand ninety-six tiles take the four-way split (0.4996 ms
  // against 0.5149 plain at m=6656, the eight-way split ties it
  // within 0.1%); beyond that the device is already full and the
  // plain launch wins (4.8839 ms against 4.9181 for the split at
  // m=202048).
  if (rows == 1) {
    unsigned splits = 1;
    if (groups >= 8) {
      if (tiles <= 64)
        splits = 8;
      else if (tiles <= 4096)
        splits = 4;
    }
    if (splits > 1) {
      const std::size_t step =
          (static_cast<std::size_t>(groups) + splits - 1) / splits;
      const std::size_t splits_used =
          (static_cast<std::size_t>(groups) + step - 1) / step;
      Check(hipMemsetAsync(y, 0, w.rows * sizeof(float), stream),
            "zero coalesced Q6_K GEMV output");
      const dim3 grid(static_cast<unsigned>(tiles), 1,
                      static_cast<unsigned>(splits_used));
      Q6KCoalescedGemvKernel<true><<<grid, 128, 0, stream>>>(
          weights, x, y, groups, static_cast<int>(step));
      Check(hipGetLastError(), "coalesced Q6_K split-K GEMV");
      return;
    }
    Q6KCoalescedGemvKernel<false><<<static_cast<unsigned>(tiles), 128, 0,
                                    stream>>>(weights, x, y, groups, 0);
    Check(hipGetLastError(), "coalesced Q6_K GEMV");
    return;
  }
  LaunchRoutedQ6KWmma(weights, x, y, w.rows,
                      static_cast<std::size_t>(groups), rows, stream);
}

void Workspace::Allocate(hipStream_t stream) {
  constexpr auto elements = gguf_plan::kChunkRows * kMaxWidth;
  packed_.Resize(elements);
  sums_.Resize(elements / 32 * sizeof(float));
  scales_.Resize(gguf_plan::kChunkRows * sizeof(float));
  // Padded projection launches can read unused rows. These never feed real
  // outputs.
  for (auto* b : {&packed_, &sums_, &scales_})
    Check(hipMemsetAsync(b->data(), 0, b->size(), stream),
          "clear W4A8 workspace");
}

void Workspace::Prepare(const float* in, std::size_t rows, std::size_t width,
                        hipStream_t stream, const float* norm_weight, float eps,
                        GgufLayout layout, const float* other) {
  if (!packed_.data() || !in || !rows || rows > gguf_plan::kChunkRows)
    throw std::invalid_argument("Muse-Glimmer W4A8: invalid activation buffer");
  if (other && (norm_weight || (width != 4096 && width != 19968)))
    throw std::invalid_argument("Muse-Glimmer W4A8: invalid gated activation");
  if (norm_weight && (width != 6656 || !(eps > 0.F)))
    throw std::invalid_argument(
        "Muse-Glimmer W4A8: invalid RMS shape or epsilon");
  if (layout != GgufLayout::kCanonical && layout != GgufLayout::kW4A8 &&
      layout != GgufLayout::kW4A8Mixed && layout != GgufLayout::kW4A8Q40)
    throw std::invalid_argument("Muse-Glimmer W4A8: invalid weight layout");
  // Phase 9: the mixed tiling projects like the uniform one (panel from
  // two rows up); the canonical layout keeps the head's WMMMA threshold.
  const bool panel =
      (layout == GgufLayout::kW4A8 || layout == GgufLayout::kW4A8Mixed ||
       layout == GgufLayout::kW4A8Q40)
          ? rows > 1
          : rows >= kHeadWmmaMinRows;
  const bool mixed_sums = layout == GgufLayout::kW4A8Mixed ||
                          layout == GgufLayout::kW4A8Q40;
  auto launch =
      [&]<int K, int T = 512, bool Normalize = false, bool Gated = false>() {
        if (mixed_sums)
          quant<K, T, Normalize, Gated, true>
              <<<rows, T, 0, stream>>>(in, static_cast<uint32_t*>(packed_.data()),
                                       static_cast<float*>(sums_.data()),
                                       static_cast<float*>(scales_.data()), panel,
                                       norm_weight, eps, other);
        else
          quant<K, T, Normalize, Gated, false>
              <<<rows, T, 0, stream>>>(in, static_cast<uint32_t*>(packed_.data()),
                                       static_cast<float*>(sums_.data()),
                                       static_cast<float*>(scales_.data()), panel,
                                       norm_weight, eps, other);
      };
  switch (width) {
    case 4096:
      if (other)
        launch.operator()<4096, 512, false, true>();
      else
        launch.operator()<4096>();
      break;
    case 6656:
      if (norm_weight)
        launch.operator()<6656, 256, true>();
      else
        launch.operator()<6656>();
      break;
    case 19968:
      if (other)
        launch.operator()<19968, 1024, false, true>();
      else
        launch.operator()<19968>();
      break;
    default:
      throw std::invalid_argument(
          "Muse-Glimmer W4A8: invalid activation width");
  }
  Check(hipGetLastError(), "pack W4A8 activations");
  rows_ = rows;
  width_ = width;
  layout_ = layout;
}

template<class Outputs, bool Mixed, bool Q40>
void Workspace::ProjectTiles(Outputs outputs, int channels,
                             hipStream_t stream) const {
  const int groups = static_cast<int>(width_ / 256);
  if (rows_ == 1) {
    LayerGemv<Outputs, Mixed, Q40>
        <<<channels / kChannels, 128, 0, stream>>>(
        outputs, static_cast<const uint4*>(packed_.data()),
        static_cast<const float*>(sums_.data()),
        static_cast<const float*>(scales_.data()), groups);
    Check(hipGetLastError(), "W4A8 tiled GEMV");
    return;
  }
  const int tiles = static_cast<int>(gguf_plan::PaddedRows(rows_) / 16);
  auto launch =
      [&]<bool Tiled, int Tiles, int Rows, int Waves, int FfnWidth = 0>(
          int count, int first) {
        Wmma<Tiles, Rows, Waves, Tiled, FfnWidth, Outputs, Mixed, Q40>
            <<<dim3(channels / kChannels, count), 32 * Waves, 0, stream>>>(
                outputs, static_cast<const I32x4*>(packed_.data()),
                static_cast<const float*>(sums_.data()),
                static_cast<const float*>(scales_.data()), groups, first);
        Check(hipGetLastError(), "W4A8 WMMA projection");
      };
  if constexpr (!Outputs::grouped) {
    if ((Mixed || Q40 || layout_ == GgufLayout::kW4A8) && tiles == 4) {
      if (width_ == 6656 && channels == 19968)
        return launch.template operator()<true, 4, 16, 32, 6656>(1, 0);
      if (width_ == 19968 && channels == 6656)
        return launch.template operator()<true, 4, 16, 32, 19968>(1, 0);
    }
  }
  auto dispatch = [&]<bool Tiled>() {
    constexpr int short_waves = Outputs::grouped ? 16 : 32;
    if constexpr (Tiled) {
      if (rows_ <= 4)
        return launch.template operator()<true, 1, 4, short_waves>(1, 0);
      if (rows_ == 5)
        return launch.template operator()<true, 1, 5, short_waves>(1, 0);
    }
    if (rows_ <= 8)
      launch.template operator()<Tiled, 1, 8, short_waves>(1, 0);
    else if (rows_ == 9)
      launch.template operator()<Tiled, 1, 9, Tiled ? 16 : 32>(1, 0);
    else {
      constexpr int waves = Tiled ? 16 : 8;
      // Grouped attention and the 78-group FFN down projection benefit
      // from more concurrent groups on paired tiles.
      if (tiles >= 2) {
        if (Outputs::grouped || (Tiled && width_ == kMaxWidth))
          launch.template operator()<true, 2, 16, 32>(tiles / 2, 0);
        else
          launch.template operator()<Tiled, 2, 16, waves>(tiles / 2, 0);
      }
      if (tiles % 2)
        launch.template operator()<Tiled, 1, 16, waves>(1, tiles - 1);
    }
  };
  if constexpr (Outputs::grouped)
    dispatch.template operator()<true>();
  else if (Mixed || Q40 || layout_ == GgufLayout::kW4A8)
    dispatch.template operator()<true>();
  else
    dispatch.template operator()<false>();
}

void Workspace::ProjectAttention(const std::array<GgufDeviceTensor, 4>& weights,
                                 const std::array<float*, 4>& outputs,
                                 hipStream_t stream) const {
  const bool q40 = layout_ == GgufLayout::kW4A8Q40;
  if ((layout_ != GgufLayout::kW4A8 && layout_ != GgufLayout::kW4A8Mixed &&
       !q40) ||
      width_ != 6656 || !rows_)
    throw std::invalid_argument("Muse-Glimmer W4A8: invalid attention input");
  Attention dst;
  for (std::size_t i = 0; i < weights.size(); ++i) {
    const auto& w = weights[i];
    if ((q40 ? !SupportedQ40Matrix(w) : !SupportedMatrix(w)) ||
        w.layout != layout_ || w.cols != width_ ||
        w.rows != (i < 2 ? 4096u : 256u) || !outputs[i])
      throw std::invalid_argument(
          "Muse-Glimmer W4A8: invalid attention matrix");
    dst.weights[i] = static_cast<const Q4*>(w.data);
    dst.out[i] = outputs[i];
  }
  if (layout_ == GgufLayout::kW4A8Mixed)
    ProjectTiles<Attention, true>(dst, 2 * (4096 + 256), stream);
  else if (q40)
    ProjectTiles<Attention, false, true>(dst, 2 * (4096 + 256), stream);
  else
    ProjectTiles<Attention>(dst, 2 * (4096 + 256), stream);
}

void Workspace::Project(const GgufDeviceTensor& w, float* out,
                        hipStream_t stream) const {
  const bool q40 = layout_ == GgufLayout::kW4A8Q40;
  if ((q40 ? !SupportedQ40Matrix(w) : !SupportedMatrix(w)) ||
      w.cols > kMaxWidth || w.layout != layout_)
    throw std::invalid_argument("Muse-Glimmer W4A8: unsupported target matrix");
  if (!out || width_ != w.cols)
    throw std::invalid_argument("Muse-Glimmer W4A8: activation shape mismatch");
  if (q40 || layout_ == GgufLayout::kW4A8 ||
      layout_ == GgufLayout::kW4A8Mixed || rows_ >= kHeadWmmaMinRows) {
    const int channels = static_cast<int>(w.rows);
    // Phase 9: the mixed tiling always takes the tiled kernels (its
    // panel and headers exist for every row count above one). Phase
    // 10B: the Q4_0 tiling takes them the same way.
    if (layout_ == GgufLayout::kW4A8Mixed)
      return ProjectTiles<Projection, true>(
          Projection{static_cast<const Q4*>(w.data), out, channels}, channels,
          stream);
    if (q40)
      return ProjectTiles<Projection, false, true>(
          Projection{static_cast<const Q4*>(w.data), out, channels}, channels,
          stream);
    return ProjectTiles<Projection>(
        Projection{static_cast<const Q4*>(w.data), out, channels}, channels,
        stream);
  }
  auto launch = [&]<int B, int R>() {
    dot<B, R><<<w.rows / (4 * R), 128, 0, stream>>>(
        static_cast<const Q4*>(w.data),
        static_cast<const uint32_t*>(packed_.data()),
        static_cast<const float*>(sums_.data()),
        static_cast<const float*>(scales_.data()), out,
        static_cast<int>(w.rows), static_cast<int>(w.cols));
  };
  switch (gguf_plan::LaunchWidth(rows_, true, true, w.type)) {
    case 1:
      launch.operator()<1, 1>();
      break;
    case 4:
      launch.operator()<4, 1>();
      break;
    case 5:
      launch.operator()<5, 1>();
      break;
    case 8:
      launch.operator()<8, 2>();
      break;
    default:
      throw std::logic_error("Muse-Glimmer W4A8: invalid launch width");
  }
  Check(hipGetLastError(), "W4A8 projection");
}
}  // namespace muse_glimmer::w4a8
