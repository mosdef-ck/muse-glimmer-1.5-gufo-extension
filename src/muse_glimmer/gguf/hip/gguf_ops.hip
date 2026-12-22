// Own work (MIT); see gguf_ops.hpp. The K-quant products call the vendored
// Gufo kernels (third_party/gufo-qwen-kernels, MIT, Gufo v0.41.0 06aea4c);
// the embedding and test dequantization use their block decode
// (quant_blocks.hpp DecodeQuantSub16).
#pragma STDC FP_CONTRACT OFF
#pragma clang fp contract(off)

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "muse_glimmer/gguf/gguf_plan.hpp"
#include "muse_glimmer/gguf/hip/gguf_ops.hpp"
#include "muse_glimmer/hip/launch_geometry.hpp"
#include "third_party/gufo-qwen-kernels/attention_q4.hpp"
#include "third_party/gufo-qwen-kernels/gemv.hpp"
#include "third_party/gufo-qwen-kernels/quant_blocks.hpp"
#include "third_party/gufo-qwen-kernels/small_batch_quant16_wave64.hpp"
#include "third_party/gufo-qwen-kernels/small_batch_rows_wave64.hpp"

namespace muse_glimmer::gguf_ops {
namespace {

namespace kq = ::muse_glimmer::gufo_kernels;

constexpr unsigned kRowThreads = 256;
constexpr unsigned kPointThreads = 256;

void CheckLaunch(const char* what) {
  const auto status = hipGetLastError();
  if (status != hipSuccess)
    throw std::runtime_error(std::string("Muse-Glimmer GGUF kernel ") + what +
                             ": " + hipGetErrorString(status));
}

kq::GgmlType ToKernelType(QuantType type) {
  switch (type) {
    case QuantType::kF32:
      return kq::GgmlType::kF32;
    case QuantType::kQ4_0:
      // The vendored kernels carry no Q4_0 decode; KQuantMatmul dispatches
      // Q4_0 to Q4_0MatmulKernel below before this mapping is reached.
      throw std::invalid_argument(
          "Muse-Glimmer GGUF: Q4_0 has no vendored kernel type");
    case QuantType::kQ8_0:
      return kq::GgmlType::kQ8_0;
    case QuantType::kQ4_K:
      return kq::GgmlType::kQ4_K;
    case QuantType::kQ5_K:
      return kq::GgmlType::kQ5_K;
    case QuantType::kQ6_K:
      return kq::GgmlType::kQ6_K;
  }
  throw std::invalid_argument("Muse-Glimmer GGUF: unknown storage type");
}

// Sum of a block's double partials, fixed tree (blockDim.x a power of two).
__device__ double BlockSumDouble(double value, double* scratch) {
  const unsigned t = threadIdx.x;
  scratch[t] = value;
  __syncthreads();
  for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
    if (t < s)
      scratch[t] += scratch[t + s];
    __syncthreads();
  }
  const double total = scratch[0];
  __syncthreads();
  return total;
}

// One sub-block of 16 values of a stored row; F32 rows are read directly.
__device__ void DecodeSixteen(QuantType type, const void* row, std::size_t sub,
                              float out[16]) {
  if (type == QuantType::kF32) {
    const float* values = static_cast<const float*>(row) + sub * 16;
    for (int j = 0; j < 16; ++j)
      out[j] = values[j];
    return;
  }
  kq::QuantSub16 decoded;
  kq::DecodeQuantSub16(static_cast<kq::GgmlType>(static_cast<int>(type)), row,
                       sub, decoded);
  for (int j = 0; j < 16; ++j)
    out[j] =
        (decoded.scale * static_cast<float>(decoded.q[j])) - decoded.offset;
}

__global__ void EmbedRowsKernel(QuantType type, const char* table,
                                std::size_t row_bytes, const std::uint32_t* ids,
                                float* out, std::size_t width, float eps) {
  __shared__ double scratch[kRowThreads];
  const std::size_t r = blockIdx.x;
  const char* row = table + static_cast<std::size_t>(ids[r]) * row_bytes;
  float* y = out + r * width;
  double sum = 0.0;
  for (std::size_t sub = threadIdx.x; sub < width / 16; sub += blockDim.x) {
    float values[16];
    DecodeSixteen(type, row, sub, values);
    for (int j = 0; j < 16; ++j) {
      y[sub * 16 + j] = values[j];
      sum += static_cast<double>(values[j] * values[j]);
    }
  }
  const double total = BlockSumDouble(sum, scratch);
  const float mean = static_cast<float>(total / static_cast<double>(width));
  const float scale = 1.0F / sqrtf(mean + eps);
  for (std::size_t sub = threadIdx.x; sub < width / 16; sub += blockDim.x)
    for (int j = 0; j < 16; ++j)
      y[sub * 16 + j] = y[sub * 16 + j] * scale;
}

struct DraftIds {
  std::uint32_t anchor, mask;
  __device__ std::uint32_t operator[](std::size_t row) const {
    return row == 0 ? anchor : mask;
  }
};

// Phase 13B-1: the same two IDs with the anchor read from the device: a
// captured graph re-reads the anchor of the round from device memory,
// while `mask` stays a launch-time constant.
struct DraftIdsPtr {
  const std::uint32_t* d_anchor;
  std::uint32_t mask;
  __device__ std::uint32_t operator[](std::size_t row) const {
    return row == 0 ? *d_anchor : mask;
  }
};

template<class Ids>
__global__ void GatherRowsKernel(QuantType type, const char* table,
                                 std::size_t row_bytes, Ids ids, float* out,
                                 std::size_t width) {
  const std::size_t r = blockIdx.x;
  const char* row = table + static_cast<std::size_t>(ids[r]) * row_bytes;
  for (std::size_t sub = threadIdx.x; sub < width / 16; sub += blockDim.x) {
    float values[16];
    DecodeSixteen(type, row, sub, values);
    for (int j = 0; j < 16; ++j)
      out[r * width + sub * 16 + j] = values[j];
  }
}

__global__ void DequantizeRowsKernel(QuantType type, const char* matrix,
                                     std::size_t row_bytes, std::size_t first,
                                     float* out, std::size_t width) {
  const std::size_t r = blockIdx.x;
  const char* row = matrix + (first + r) * row_bytes;
  for (std::size_t sub = threadIdx.x; sub < width / 16; sub += blockDim.x) {
    float values[16];
    DecodeSixteen(type, row, sub, values);
    for (int j = 0; j < 16; ++j)
      out[r * width + sub * 16 + j] = values[j];
  }
}

template<bool AddResidual, bool StoreTap = false>
__global__ void RmsNormKernel(const float* in, const float* weight, float* out,
                              std::size_t width, float eps, float* tap,
                              std::size_t tap_stride) {
  __shared__ double scratch[kRowThreads];
  const std::size_t r = blockIdx.x;
  const float* x = in + r * width;
  float* y = out + r * width;
  double sum = 0.0;
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x)
    sum += static_cast<double>(x[i] * x[i]);
  const double total = BlockSumDouble(sum, scratch);
  const float mean = static_cast<float>(total / static_cast<double>(width));
  const float scale = 1.0F / sqrtf(mean + eps);
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
    const float normed = x[i] * scale;
    if constexpr (AddResidual) {
      // Round where the unfused kernel stored the weighted branch. An FMA
      // with the residual would change the target's verification logits.
      y[i] += __fmul_rn(normed, weight[i]);
      if constexpr (StoreTap)
        tap[r * tap_stride + i] = y[i];
    } else {
      y[i] = weight ? normed * weight[i] : normed;
    }
  }
}

// Phase 13A: the fused residual add and the RMSNorm that follows it. One
// block per row: r replaces the residual exactly where AddKernel would have
// stored it, the same BlockSumDouble tree RmsNormKernel uses reduces the
// row double squares of r, and normed receives (r * scale) * weight. The
// per-thread loop stride, the FP32 rounding and the scale match the
// separate launches bit for bit.
__global__ void ResidualAddRmsNormKernel(float* residual, const float* delta,
                                         const float* weight, float* normed,
                                         std::size_t width, float eps) {
  __shared__ double scratch[kRowThreads];
  const std::size_t r = blockIdx.x;
  float* x = residual + r * width;
  const float* d = delta + r * width;
  float* y = normed + r * width;
  double sum = 0.0;
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
    const float v = x[i] + d[i];
    x[i] = v;
    sum += static_cast<double>(v * v);
  }
  const double total = BlockSumDouble(sum, scratch);
  const float mean = static_cast<float>(total / static_cast<double>(width));
  const float scale = 1.0F / sqrtf(mean + eps);
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
    const float normed_value = x[i] * scale;
    y[i] = normed_value * weight[i];
  }
}

// Phase 15B: the post-attention residual add fused with the FFN input
// norm that follows it (and the post-FFN residual add fused with the next
// layer's attention norm). One block of kRowThreads threads per row.
// Pass 1 reduces the branch squares through the same BlockSumDouble tree
// RmsNormKernel<true> uses. Pass 2 replaces the residual with the exact
// FP32 rounding of the separate kernels (the weighted branch multiplies
// with __fmul_rn like RmsNormKernel's add), optionally taps the new rows,
// keeps up to kRegMax of them per thread and reduces their squares. Pass
// 3 writes the normed rows from those registers, or re-reads the residual
// for rows wider than kRowThreads * kRegMax. The per-thread element
// order, the double reductions and the FP32 roundings match the two
// separate launches bit for bit.
template<bool StoreTap = false>
__global__ void PostNormAddRmsNormKernel(const float* branch,
                                         const float* post_weight,
                                         float* residual,
                                         const float* next_weight,
                                         float* normed, std::size_t width,
                                         float post_eps, float next_eps,
                                         float* tap, std::size_t tap_stride) {
  __shared__ double scratch[kRowThreads];
  const std::size_t r = blockIdx.x;
  const float* b = branch + r * width;
  float* x = residual + r * width;
  float* y = normed + r * width;
  double sum1 = 0.0;
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x)
    sum1 += static_cast<double>(b[i] * b[i]);
  const double total1 = BlockSumDouble(sum1, scratch);
  const float scale1 = 1.0F / sqrtf(static_cast<float>(total1 /
                                                       static_cast<double>(width)) +
                                    post_eps);
  // kRowThreads * kRegMax = 8192 keeps the 6656-wide hidden rows
  // register-resident (26 values per thread).
  constexpr unsigned kRegMax = 32;
  float reg_v[kRegMax];
  double sum2 = 0.0;
  if (width <= static_cast<std::size_t>(blockDim.x) * kRegMax) {
    // Static register indexes: the unrolled bounds keep reg_v out of
    // local memory, and the guard preserves the strided element order.
#pragma unroll
    for (unsigned k = 0; k < kRegMax; ++k) {
      const std::size_t i =
          threadIdx.x + static_cast<std::size_t>(k) * blockDim.x;
      if (i < width) {
        const float normed_branch = b[i] * scale1;
        const float v = x[i] + __fmul_rn(normed_branch, post_weight[i]);
        x[i] = v;
        if constexpr (StoreTap)
          tap[r * tap_stride + i] = v;
        reg_v[k] = v;
        sum2 += static_cast<double>(v * v);
      }
    }
  } else {
    for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
      const float normed_branch = b[i] * scale1;
      const float v = x[i] + __fmul_rn(normed_branch, post_weight[i]);
      x[i] = v;
      if constexpr (StoreTap)
        tap[r * tap_stride + i] = v;
      sum2 += static_cast<double>(v * v);
    }
  }
  const double total2 = BlockSumDouble(sum2, scratch);
  const float scale2 = 1.0F / sqrtf(static_cast<float>(total2 /
                                                       static_cast<double>(width)) +
                                    next_eps);
  if (width <= static_cast<std::size_t>(blockDim.x) * kRegMax) {
#pragma unroll
    for (unsigned k = 0; k < kRegMax; ++k) {
      const std::size_t i =
          threadIdx.x + static_cast<std::size_t>(k) * blockDim.x;
      if (i < width)
        y[i] = next_weight ? (reg_v[k] * scale2) * next_weight[i]
                           : (reg_v[k] * scale2);
    }
  } else {
    for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
      const float v = x[i];
      y[i] = next_weight ? (v * scale2) * next_weight[i] : (v * scale2);
    }
  }
}

constexpr unsigned kHeadThreads = 128;

__global__ void HeadRmsNormKernel(float* values, const float* weight,
                                  std::size_t heads, std::size_t dim,
                                  std::size_t row_stride, float eps) {
  __shared__ double scratch[kHeadThreads];
  const std::size_t r = blockIdx.x;
  const std::size_t h = blockIdx.y;
  float* x = values + r * row_stride + h * dim;
  double sum = 0.0;
  for (std::size_t i = threadIdx.x; i < dim; i += blockDim.x)
    sum += static_cast<double>(x[i] * x[i]);
  const double total = BlockSumDouble(sum, scratch);
  const float mean = static_cast<float>(total / static_cast<double>(dim));
  const float scale = 1.0F / sqrtf(mean + eps);
  for (std::size_t i = threadIdx.x; i < dim; i += blockDim.x)
    x[i] = (x[i] * scale) * weight[i];
  (void)heads;
}

__global__ void RopeNormKernel(float* values, std::size_t heads,
                               std::size_t dim, std::size_t start,
                               const float* cosines, const float* sines) {
  const std::size_t r = blockIdx.x;
  const std::size_t h = blockIdx.y;
  const std::size_t half = dim / 2;
  float* x = values + (r * heads + h) * dim;
  const std::size_t position = start + r;
  for (std::size_t i = threadIdx.x; i < half; i += blockDim.x) {
    const float c = cosines[position * half + i];
    const float s = sines[position * half + i];
    const float x0 = x[2 * i];
    const float x1 = x[2 * i + 1];
    x[2 * i] = x0 * c - x1 * s;
    x[2 * i + 1] = x0 * s + x1 * c;
  }
}

// [tile][KV head][8-channel group][position within tile][channel].
// The score lanes for consecutive positions read adjacent groups of four
// half2s. Values remain row-major as their lanes read consecutive channels.
// Offsets are std::size_t throughout: at the 1048576 maximum the largest
// index is a drafter without a window (1048592 positions x 1024 channels =
// 1,073,758,208 half elements), which fits 32 bits today but must not depend
// on that.
template<bool Draft>
__device__ std::size_t KeyOffset(std::size_t position, std::size_t channel) {
  constexpr std::size_t tile = Draft ? kDraftKeyTile : kTargetKeyTile;
  constexpr std::size_t width = (Draft ? 8 : 2) * 128;
  return (position / tile) * (tile * width) + (channel / 8) * (tile * 8) +
         (position % tile) * 8 + channel % 8;
}

// One wave per 128-channel head. The four values per lane are 32
// channels apart. Reduce 64 and 32 apart first, then 16 through 1,
// in exactly the same tree as HeadRmsNormKernel's double reduction.
// `kv_capacity` > 0 stores position p at p % kv_capacity (the
// sliding-window ring); 0 is the linear layout.
template<bool Rotate>
__global__ void PrepareHeads128Kernel(float* q, const float* k, const float* v,
                                      const float* q_weight,
                                      const float* k_weight, __half* k_cache,
                                      __half* v_cache, std::size_t start,
                                      float eps, const float* cosines,
                                      const float* sines, bool tiled_keys,
                                      std::size_t kv_capacity,
                                      const std::size_t* d_start = nullptr) {
  const unsigned lane = threadIdx.x;
  const bool key = blockIdx.y >= 32;
  const unsigned head = key ? blockIdx.y - 32 : blockIdx.y;
  // Phase 13B-2: d_start reads the first position of a captured graph
  // round from the device; the launch-time start applies when it is null.
  const auto pos = (d_start ? *d_start : start) + blockIdx.x;
  const unsigned base = (blockIdx.x * (key ? 2 : 32) + head) * 128;
  const float* input = key ? k : q;
  const float* weight = key ? k_weight : q_weight;
  float x[4];
  double squares[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x[i] = input[base + lane + 32 * i];
    squares[i] = static_cast<double>(x[i] * x[i]);
  }
  double total = (squares[0] + squares[2]) + (squares[1] + squares[3]);
#pragma unroll
  for (int step = 16; step; step /= 2)
    total += __shfl_xor(total, step, 32);
  const float scale = 1.F / sqrtf(static_cast<float>(total / 128.0) + eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned col = lane + 32 * i;
    float normalized = (x[i] * scale) * weight[col];
    if constexpr (Rotate) {
      const auto pair = pos * 64 + col / 2;
      const float c = cosines[pair], s = sines[pair];
      const float neighbor = __shfl_xor(normalized, 1, 32);
      const float x0 = lane % 2 ? neighbor : normalized;
      const float x1 = lane % 2 ? normalized : neighbor;
      normalized = lane % 2 ? x0 * s + x1 * c : x0 * c - x1 * s;
    }
    if (key) {
      const std::size_t slot = kv_capacity ? pos % kv_capacity : pos;
      const auto index = (slot * 2 + head) * 128 + col;
      const auto key_index =
          tiled_keys ? KeyOffset<false>(slot, head * 128 + col) : index;
      k_cache[key_index] = __float2half_rn(normalized);
      v_cache[index] = __float2half_rn(v[base + col]);
    } else {
      q[base + col] = normalized;
    }
  }
}

__global__ void WriteKvKernel(const float* k, const float* v, void* k_cache,
                              void* v_cache, std::size_t count,
                              std::size_t offset, const std::size_t* d_start,
                              bool fp32,
                              unsigned tiled_width, std::size_t width,
                              std::size_t kv_capacity) {
  const std::size_t i =
      (static_cast<std::size_t>(blockIdx.y) * gridDim.x + blockIdx.x) *
          blockDim.x +
      threadIdx.x;
  if (i >= count)
    return;
  // Ring: the element index folds into kv_capacity rows; the row width
  // cancels ((p % cap) * width + c == (p * width + c) % (cap * width)).
  // Phase 13B-1: d_start reads the first position from the device (a
  // captured graph replays at the next position without new node params);
  // the launch-time offset applies when it is null.
  std::size_t element = (d_start ? *d_start * width : offset) + i;
  if (kv_capacity)
    element %= kv_capacity * width;
  if (fp32) {
    static_cast<float*>(k_cache)[element] = k[i];
    static_cast<float*>(v_cache)[element] = v[i];
  } else {
    auto key_index = element;
    if (tiled_width) {
      const std::size_t j = element;
      key_index = tiled_width == 1024 ? KeyOffset<true>(j / 1024, j % 1024)
                                      : KeyOffset<false>(j / 256, j % 256);
    }
    static_cast<__half*>(k_cache)[key_index] = __float2half_rn(k[i]);
    static_cast<__half*>(v_cache)[element] = __float2half_rn(v[i]);
  }
}

template<bool Fp32>
__device__ float CacheValue(const void* cache, std::size_t index) {
  if constexpr (Fp32)
    return static_cast<const float*>(cache)[index];
  else
    return __half2float(static_cast<const __half*>(cache)[index]);
}

constexpr std::size_t kTile = gguf_plan::kAttentionTile;

// One work-group per (row, query head); blockDim.x == dim (<= 256).
template<bool Fp32>
__global__ void AttentionKernel(const float* q, const void* k_cache,
                                const void* v_cache, float* out,
                                std::size_t start, std::size_t q_heads,
                                std::size_t kv_heads, std::size_t dim,
                                std::size_t window, float scale,
                                std::size_t kv_capacity) {
  extern __shared__ float lds[];
  const std::size_t stride = dim + 1;            // padded key rows
  float* qs = lds;                               // [dim]
  float* keys = qs + dim;                        // [kTile][dim + 1]
  float* probabilities = keys + kTile * stride;  // [kTile]
  float* reduce = probabilities + kTile;         // [kTile]
  const std::size_t r = blockIdx.x;
  const std::size_t h = blockIdx.y;
  const std::size_t t = threadIdx.x;
  const std::size_t position = start + r;
  const std::size_t kv = h / (q_heads / kv_heads);
  const std::size_t width = kv_heads * dim;
  const std::size_t first = gguf_plan::FirstKey(position, window);
  qs[t] = q[(r * q_heads + h) * dim + t];
  float m = -INFINITY;
  float l = 0.0F;
  float acc = 0.0F;
  __syncthreads();
  for (std::size_t tile = first; tile <= position; tile += kTile) {
    const std::size_t n =
        position + 1 - tile < kTile ? position + 1 - tile : kTile;
    for (std::size_t f = t; f < n * dim; f += dim) {
      const std::size_t key = f / dim;
      const std::size_t d = f % dim;
      const std::size_t slot =
          kv_capacity ? (tile + key) % kv_capacity : tile + key;
      keys[key * stride + d] =
          CacheValue<Fp32>(k_cache, slot * width + kv * dim + d);
    }
    __syncthreads();
    float s = -INFINITY;
    if (t < n) {
      float dot = 0.0F;
      for (std::size_t d = 0; d < dim; ++d)
        dot += qs[d] * keys[t * stride + d];
      s = dot * scale;
    }
    if (t < kTile)
      reduce[t] = s;
    __syncthreads();
    for (std::size_t half = kTile / 2; half > 0; half >>= 1) {
      if (t < half)
        reduce[t] = fmaxf(reduce[t], reduce[t + half]);
      __syncthreads();
    }
    const float tile_max = reduce[0];
    __syncthreads();
    const float m_new = fmaxf(m, tile_max);
    const float p = t < n ? expf(s - m_new) : 0.0F;
    if (t < kTile) {
      probabilities[t] = p;
      reduce[t] = p;
    }
    __syncthreads();
    for (std::size_t half = kTile / 2; half > 0; half >>= 1) {
      if (t < half)
        reduce[t] = reduce[t] + reduce[t + half];
      __syncthreads();
    }
    const float tile_sum = reduce[0];
    const float alpha = expf(m - m_new);
    l = l * alpha + tile_sum;
    float weighted = 0.0F;
    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t slot =
          kv_capacity ? (tile + i) % kv_capacity : tile + i;
      weighted += probabilities[i] *
                  CacheValue<Fp32>(v_cache, slot * width + kv * dim + t);
    }
    acc = acc * alpha + weighted;
    m = m_new;
    __syncthreads();
  }
  out[(r * q_heads + h) * dim + t] = acc / l;
}

// The target uses two KV heads and the drafter uses eight. One lane
// owns one score and two output channels. Keep paired keys in binary16 in
// LDS (65 pairs per row to avoid bank conflicts), widening only for the dot.
// The arithmetic must match AttentionKernel even on a partial final tile.
static_assert(kTile == 64);
constexpr unsigned kKeyStride = 65;

// The generic tree first combines lanes i and i+32, then halves its stride.
// Each wave repeats that tree and broadcasts lane 0 in the same order.
template<bool Max>
__device__ float ReducePair(float a, float b) {
  float x = Max ? fmaxf(a, b) : a + b;
#pragma unroll
  for (int step = 16; step > 0; step >>= 1) {
    const float y = __shfl_down(x, step, 32);
    x = Max ? fmaxf(x, y) : x + y;
  }
  return __shfl(x, 0, 32);
}

template<bool Max>
__device__ float ReduceTile(const float* values, unsigned lane) {
  return ReducePair<Max>(values[lane], values[lane + 32]);
}

// Short appends do not expose enough independent heads to fill the
// GPU. Work on several 64-key tiles at once within a head, then replay
// their contributions in sequence. Each tile must use the maximum *through
// that tile* for its exponentials. Combining independent softmaxes changes
// the rounding and can change the greedy sequence.
template<unsigned Tiles, bool Draft = false>
__global__ void ParallelAttention128(const float* __restrict__ q,
                                     const __half2* __restrict__ k,
                                     const __half2* __restrict__ v,
                                     float* __restrict__ out,
                                     const std::size_t* d_start,
                                     std::size_t start, std::size_t window,
                                     float scale, std::size_t block_end,
                                     std::size_t kv_capacity) {
  static_assert(kTile == 64 && Tiles >= 2);
  const unsigned lane = threadIdx.x % kTile;
  const unsigned group = threadIdx.x / kTile;
  const unsigned offset = (blockIdx.x * 32 + blockIdx.y) * 128;
  constexpr unsigned heads = Draft ? 8 : 2;
  constexpr unsigned stride = heads * 64;
  const unsigned kv = blockIdx.y / (32 / heads);
  // Phase 13B-1: d_start reads the first position of the round from the
  // device (captured graphs). When it is set, `block_end` is the length
  // of the draft block beyond that position, not an absolute position.
  const std::size_t base = d_start ? *d_start : start;
  const std::size_t position = base + blockIdx.x;
  const std::size_t first = gguf_plan::FirstKey(position, window);
  // Only the left edge moves for a noncausal proposal block.
  const std::size_t last =
      Draft ? (d_start ? base + block_end : block_end) : position;
  __shared__ float query[128], scores[Tiles][kTile], probs[Tiles][kTile];
  __shared__ float maxima[Tiles], totals[Tiles];
  __shared__ float weighted0[Tiles][kTile], weighted1[Tiles][kTile];
  if (threadIdx.x < 128)
    query[threadIdx.x] = q[offset + threadIdx.x];
  float m = -INFINITY, sum = 0, acc0 = 0, acc1 = 0;
  __syncthreads();
  for (std::size_t chunk = first; chunk <= last; chunk += kTile * Tiles) {
    const std::size_t tile = chunk + group * kTile;
    const std::size_t count =
        tile > last ? 0 : (last + 1 - tile < 64 ? last + 1 - tile : 64);
    float score = -INFINITY;
    if (lane < count) {
      const std::size_t slot =
          kv_capacity ? (tile + lane) % kv_capacity : tile + lane;
      float dot = 0;
#pragma unroll 16
      for (unsigned d = 0; d < 64; ++d) {
        const auto index = KeyOffset<Draft>(slot, kv * 128 + 2 * d);
        const auto pair = __half22float2(k[index / 2]);
        dot += query[2 * d] * pair.x;
        dot += query[2 * d + 1] * pair.y;
      }
      score = dot * scale;
    }
    scores[group][lane] = score;
    __syncthreads();
    const float high = ReduceTile<true>(scores[group], lane % 32);
    if (!lane)
      maxima[group] = high;
    __syncthreads();
    float through = m;
#pragma unroll
    for (unsigned i = 0; i < Tiles; ++i)
      if (i <= group)
        through = fmaxf(through, maxima[i]);
    probs[group][lane] = lane < count ? expf(score - through) : 0.F;
    __syncthreads();
    const float mass = ReduceTile<false>(probs[group], lane % 32);
    if (!lane)
      totals[group] = mass;
    float x = 0, y = 0;
#pragma unroll 16
    for (unsigned i = 0; i < count; ++i) {
      const std::size_t slot =
          kv_capacity ? (tile + i) % kv_capacity : tile + i;
      const auto pair = __half22float2(v[slot * stride + kv * 64 + lane]);
      x += probs[group][i] * pair.x;
      y += probs[group][i] * pair.y;
    }
    weighted0[group][lane] = x;
    weighted1[group][lane] = y;
    __syncthreads();
    // Inactive tail groups have maximum -inf and zero mass. The next
    // scores barrier protects these arrays until the fold is complete.
#pragma unroll
    for (unsigned i = 0; i < Tiles; ++i) {
      const float next = fmaxf(m, maxima[i]);
      const float alpha = expf(m - next);
      m = next;
      if (!group) {
        sum = sum * alpha + totals[i];
        acc0 = acc0 * alpha + weighted0[i][lane];
        acc1 = acc1 * alpha + weighted1[i][lane];
      }
    }
  }
  if (!group) {
    out[offset + 2 * lane] = acc0 / sum;
    out[offset + 2 * lane + 1] = acc1 / sum;
  }
}

// Four adjacent query heads share each load from the same KV head. A wave
// covers 64 keys in two halves, folding them in the same order as ReduceTile.
// Only full target prefill chunks have enough waves to amortize this grouping.
constexpr unsigned kPrefillHeads = 4;
// Rows >= 16 without a block end now take FlashPrefillAttention128, so
// this grouped route is no longer launched; kept intact, hence unused.
__attribute__((unused)) __global__ void PrefillAttention128(
    const float* __restrict__ q, const __half2* __restrict__ k,
    const __half2* __restrict__ v, float* __restrict__ out,
    std::size_t start, std::size_t window, float scale,
    std::size_t kv_capacity) {
  constexpr unsigned heads = kPrefillHeads;
  static_assert(kTile == 64 && kTargetKeyTile == 64 && 16 % heads == 0);
  const unsigned lane = threadIdx.x;
  const unsigned head = blockIdx.y * heads;
  const unsigned kv = head / 16;
  const unsigned offset = (blockIdx.x * 32 + head) * 128;
  const std::size_t position = start + blockIdx.x;
  const std::size_t first = gguf_plan::FirstKey(position, window);
  __shared__ float query[heads][128];
  float m[heads], sum[heads] = {}, acc[heads][4] = {};
#pragma unroll
  for (unsigned h = 0; h < heads; ++h) {
#pragma unroll
    for (unsigned j = 0; j < 4; ++j)
      query[h][lane + 32 * j] = q[offset + h * 128 + lane + 32 * j];
    m[h] = -INFINITY;
  }
  __syncthreads();
  for (std::size_t tile = first; tile <= position; tile += kTile) {
    const std::size_t count =
        position + 1 - tile < 64 ? position + 1 - tile : 64;
    float dot[heads][2] = {};
    // Inactive lanes read the first valid key and contribute zero mass.
    const std::size_t lo_raw = tile + (lane < count ? lane : 0);
    const std::size_t hi_raw = tile + (lane + 32 < count ? lane + 32 : 0);
    const std::size_t lo = kv_capacity ? lo_raw % kv_capacity : lo_raw;
    const std::size_t hi = kv_capacity ? hi_raw % kv_capacity : hi_raw;
#pragma unroll 8
    for (unsigned d = 0; d < 64; ++d) {
      const unsigned channel = kv * 128 + 2 * d;
      const auto a = __half22float2(k[KeyOffset<false>(lo, channel) / 2]);
      const auto b = __half22float2(k[KeyOffset<false>(hi, channel) / 2]);
#pragma unroll
      for (unsigned h = 0; h < heads; ++h) {
        const float x = query[h][2 * d], y = query[h][2 * d + 1];
        dot[h][0] += x * a.x;
        dot[h][1] += x * b.x;
        dot[h][0] += y * a.y;
        dot[h][1] += y * b.y;
      }
    }
    float alpha[heads], p[heads][2];
#pragma unroll
    for (unsigned h = 0; h < heads; ++h) {
      const float a = lane < count ? dot[h][0] * scale : -INFINITY;
      const float b = lane + 32 < count ? dot[h][1] * scale : -INFINITY;
      const float next = fmaxf(m[h], ReducePair<true>(a, b));
      p[h][0] = lane < count ? expf(a - next) : 0.F;
      p[h][1] = lane + 32 < count ? expf(b - next) : 0.F;
      alpha[h] = expf(m[h] - next);
      sum[h] = sum[h] * alpha[h] + ReducePair<false>(p[h][0], p[h][1]);
      m[h] = next;
    }
    float weighted[heads][4] = {};
#pragma unroll
    for (unsigned half = 0; half < 2; ++half) {
#pragma unroll 8
      for (unsigned i = 0; i < 32 && 32 * half + i < count; ++i) {
        const std::size_t pos = tile + 32 * half + i;
        const auto index = (kv_capacity ? pos % kv_capacity : pos) * 128 +
                           kv * 64 + lane;
        const auto a = __half22float2(v[index]);
        const auto b = __half22float2(v[index + 32]);
#pragma unroll
        for (unsigned h = 0; h < heads; ++h) {
          const float prob = __shfl(p[h][half], i, 32);
          weighted[h][0] += a.x * prob;
          weighted[h][1] += a.y * prob;
          weighted[h][2] += b.x * prob;
          weighted[h][3] += b.y * prob;
        }
      }
    }
#pragma unroll
    for (unsigned h = 0; h < heads; ++h)
#pragma unroll
      for (unsigned j = 0; j < 4; ++j)
        acc[h][j] = acc[h][j] * alpha[h] + weighted[h][j];
  }
#pragma unroll
  for (unsigned h = 0; h < heads; ++h)
#pragma unroll
    for (unsigned j = 0; j < 4; ++j)
      out[offset + h * 128 + 2 * lane + (j / 2) * 64 + j % 2] =
          acc[h][j] / sum[h];
}

// One 32-channel group per wave. The offset is measured in units of the
// rounded FP16 scale. This is Meta's fractional representation, not the
// signed zero point used by some integer formats.
struct KvGroup {
  __half scale, offset;
  unsigned char pairs[16];
};
static_assert(sizeof(KvGroup) == gguf_plan::kKvGroupBytes);

__device__ __forceinline__ __half2 LoadPair(const __half2* cache,
                                            std::size_t index) {
  return cache[index];
}

__device__ __forceinline__ __half2 LoadPair(const KvGroup* cache,
                                            std::size_t index) {
  const auto& group = cache[index / 16];
  const unsigned byte = group.pairs[index % 16];
  const float d = __half2float(group.scale), z = __half2float(group.offset);
  return __floats2half2_rn(((byte & 15u) + z) * d, ((byte >> 4) + z) * d);
}

// Phase 2: WMMA FlashAttention-2 prefill for full 16-row blocks. The 16:1
// GQA split (32 query heads over 2 KV heads) lets one workgroup own 16
// query rows plus the four query heads of a single KV head; each of the
// four wave32s computes one head with 16x16x16 binary16 WMMA, FP32
// accumulation, an FP32 online softmax and the causal / sliding-window
// masks. Q and P round to binary16 for the matrix cores, so a full block
// tracks the FP32 reference within FP16 rounding instead of bit for bit.
typedef __fp16 f16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

// Split-K scratch layout, shared by the Phase 6 GQA decode and the
// Phase 15A verification flash kernels: ((row * 32 + head) * Splits +
// split) * 130 floats per (row, head, split); word 0 = m, word 1 = sum,
// words 2..129 = one accumulator per output dimension. MergeGlobalSplits
// folds the partials exactly.
constexpr unsigned kGqaSplitWords = 130;

// The IEEE bits of a binary16 value as the matrix cores' __fp16 operand;
// __half and __fp16 are distinct types here, so the union pun is the free
// conversion between them.
__device__ __forceinline__ __fp16 HalfBits(unsigned short bits) {
  union {
    unsigned short raw;
    __fp16 value;
  } pun;
  pun.raw = bits;
  return pun.value;
}

// Sixteen contiguous binary16 values of one LDS row as a matrix-core
// operand; the wave32 lane mapping keeps both halves of the wave equal.
__device__ __forceinline__ f16x16 WmmaRow(const __half2* row) {
  f16x16 a;
#pragma unroll
  for (unsigned j = 0; j < 8; ++j) {
    const __half2 pair = row[j];
    a[2 * j] = HalfBits(static_cast<__half_raw>(pair.x).x);
    a[2 * j + 1] = HalfBits(static_cast<__half_raw>(pair.y).x);
  }
  return a;
}

// GlobalQ4 swaps the cooperative __half2 loads for the linear Q4 KvGroup
// cache of the global layers; everything after the loaders is unchanged.
template<bool GlobalQ4 = false>
__global__ void FlashPrefillAttention128(
    const float* __restrict__ q,
    const std::conditional_t<GlobalQ4, KvGroup, __half2>* __restrict__ k,
    const std::conditional_t<GlobalQ4, KvGroup, __half2>* __restrict__ v,
    float* __restrict__ out, std::size_t rows, std::size_t start,
    std::size_t window, float scale, std::size_t kv_capacity,
    const std::size_t* d_start = nullptr) {
  // Phase 13B-2: d_start reads the first position of a captured graph
  // round from the device; the launch-time start applies when it is null.
  const std::size_t s = d_start ? *d_start : start;
  // 132 halves per K/V/Q row and 76 per probability row keep the fragment
  // loads and the P exchange clear of LDS bank conflicts.
  __shared__ __half2 keyTile[64][66];
  __shared__ __half2 valTile[64][66];
  __shared__ __half2 queryTile[4][16][66];
  __shared__ __half probTile[4][16][76];
  const unsigned tid = threadIdx.x;
  const unsigned wave = tid >> 5;
  const unsigned lane = tid & 31;
  const unsigned n = lane & 15;
  const unsigned halfId = lane >> 4;
  const std::size_t row0 = std::size_t(blockIdx.x) * 16;
  const std::size_t head = std::size_t(blockIdx.y) * 4 + wave;
  const unsigned kv = blockIdx.y >> 2;
  const std::size_t lastRow = rows - 1 < row0 + 15 ? rows - 1 : row0 + 15;
  const std::size_t lastKey = s + lastRow;
  const std::size_t firstKey = gguf_plan::FirstKey(s + row0, window);
  // This lane's eight fragment rows: position, window left edge, validity.
  std::size_t pos[8], first[8];
  bool live[8];
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    const std::size_t row = row0 + 2 * i + halfId;
    pos[i] = s + row;
    first[i] = gguf_plan::FirstKey(pos[i], window);
    live[i] = row < rows;
  }
  f32x8 acc[8];
  float m[8], sum[8];
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    m[i] = -INFINITY;
    sum[i] = 0.F;
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) acc[i][j] = 0.F;
  }
  // Q rounds to binary16 once per workgroup; the four waves share one KV
  // head, hence the K/V tiles loaded per key tile below.
#pragma unroll
  for (unsigned h = 0; h < 4; ++h) {
    const std::size_t base = (std::size_t(blockIdx.y) * 4 + h) * 128;
#pragma unroll
    for (unsigned j = 0; j < 16; ++j) {
      const unsigned i = tid + 128 * j;
      const std::size_t row = row0 + (i >> 7);
      const std::size_t safe = row < rows ? row : rows - 1;
      reinterpret_cast<__half*>(&queryTile[h][i >> 7][0])[i & 127] =
          __float2half(q[safe * 4096 + base + (i & 127)]);
    }
  }
  __syncthreads();
  for (std::size_t tile = firstKey; tile <= lastKey; tile += 64) {
    // The 64 x 128 K and V tiles of this KV head, loaded once per tile.
    // Tail keys clamp to the last valid key so the ring never reads past
    // the cache; the mask below drops them from the softmax anyway.
#pragma unroll
    for (unsigned pass = 0; pass < 8; ++pass) {
      const unsigned g = tid + 128 * pass;
      const unsigned key = g >> 4;
      const unsigned c8 = g & 15;
      const std::size_t loaded = tile + key < lastKey ? tile + key : lastKey;
      const std::size_t slot = kv_capacity ? loaded % kv_capacity : loaded;
      __half2* dst = &keyTile[key][c8 * 4];
      if constexpr (GlobalQ4) {
        const std::size_t base = slot * 128 + kv * 64 + c8 * 4;
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) dst[j] = LoadPair(k, base + j);
      } else {
        const std::size_t base = KeyOffset<false>(slot, kv * 128 + c8 * 8) / 2;
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) dst[j] = k[base + j];
      }
    }
#pragma unroll 8
    for (unsigned pass = 0; pass < 32; ++pass) {
      const unsigned h2 = tid + 128 * pass;
      const unsigned key = h2 >> 6;
      const std::size_t loaded = tile + key < lastKey ? tile + key : lastKey;
      const std::size_t slot = kv_capacity ? loaded % kv_capacity : loaded;
      if constexpr (GlobalQ4)
        valTile[key][h2 & 63] = LoadPair(v, slot * 128 + kv * 64 + (h2 & 63));
      else
        valTile[key][h2 & 63] = v[slot * 128 + kv * 64 + (h2 & 63)];
    }
    __syncthreads();
    // S = Q @ K^T for one head: 16 rows x 64 keys over 128 dims.
    f32x8 score[4];
#pragma unroll
    for (unsigned nt = 0; nt < 4; ++nt)
#pragma unroll
      for (unsigned j = 0; j < 8; ++j) score[nt][j] = 0.F;
#pragma unroll
    for (unsigned kt = 0; kt < 8; ++kt) {
      const f16x16 a = WmmaRow(&queryTile[wave][n][kt * 8]);
#pragma unroll
      for (unsigned nt = 0; nt < 4; ++nt) {
        const f16x16 b = WmmaRow(&keyTile[nt * 16 + n][kt * 8]);
        score[nt] =
            __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, score[nt]);
      }
    }
    // Causal and sliding-window masks, then the FP32 online softmax over
    // the tile's 64 keys. The fragment row of lane (n, halfId) is 2*i +
    // halfId; the xor tree below stays inside the lane's half-wave.
    float s[4][8], rowMax[8], alpha[8], rowSum[8];
#pragma unroll
    for (unsigned nt = 0; nt < 4; ++nt)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const std::size_t key = tile + nt * 16 + n;
        const bool ok = live[i] && key <= pos[i] && key >= first[i];
        s[nt][i] = ok ? score[nt][i] * scale : -INFINITY;
      }
#pragma unroll
    for (unsigned i = 0; i < 8; ++i)
      rowMax[i] = fmaxf(fmaxf(s[0][i], s[1][i]), fmaxf(s[2][i], s[3][i]));
#pragma unroll
    for (unsigned mask = 1; mask <= 8; mask <<= 1)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i)
        rowMax[i] = fmaxf(rowMax[i], __shfl_xor(rowMax[i], mask, 32));
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      float next = fmaxf(m[i], rowMax[i]);
      // A fully masked tail row keeps the state finite; it is never read.
      if (next == -INFINITY) next = 0.F;
      alpha[i] = expf(m[i] - next);
      m[i] = next;
      rowSum[i] = 0.F;
#pragma unroll
      for (unsigned nt = 0; nt < 4; ++nt) {
        const float p = expf(s[nt][i] - next);
        s[nt][i] = p;
        rowSum[i] += p;
      }
    }
#pragma unroll
    for (unsigned mask = 1; mask <= 8; mask <<= 1)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i)
        rowSum[i] += __shfl_xor(rowSum[i], mask, 32);
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      sum[i] = sum[i] * alpha[i] + rowSum[i];
#pragma unroll
      for (unsigned nt = 0; nt < 8; ++nt) acc[nt][i] *= alpha[i];
    }
    // P @ V: the probabilities cross the wave through LDS as binary16.
    __half* prob = reinterpret_cast<__half*>(&probTile[wave][0][0]);
#pragma unroll
    for (unsigned nt = 0; nt < 4; ++nt)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i)
        prob[(2 * i + halfId) * 76 + nt * 16 + n] = __float2half(s[nt][i]);
    __syncthreads();
#pragma unroll
    for (unsigned kt = 0; kt < 4; ++kt) {
      const f16x16 a = WmmaRow(
          reinterpret_cast<const __half2*>(&probTile[wave][n][kt * 16]));
#pragma unroll
      for (unsigned nt = 0; nt < 8; ++nt) {
        f16x16 b;
        const unsigned col = nt * 8 + (n >> 1);
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
          const __half2 lo = valTile[kt * 16 + 2 * j][col];
          const __half2 hi = valTile[kt * 16 + 2 * j + 1][col];
          const __half_raw l0 = lo.x, l1 = lo.y, h0 = hi.x, h1 = hi.y;
          b[2 * j] = HalfBits(n & 1 ? l1.x : l0.x);
          b[2 * j + 1] = HalfBits(n & 1 ? h1.x : h0.x);
        }
        acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[nt]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    const std::size_t row = row0 + 2 * i + halfId;
    if (row >= rows)
      continue;
    const std::size_t base = row * 4096 + head * 128 + n;
#pragma unroll
    for (unsigned nt = 0; nt < 8; ++nt)
      out[base + nt * 16] = acc[nt][i] / sum[i];
  }
}


// Phase 10A: the dedicated GlobalQ4 flash prefill. The generic
// FlashPrefillAttention128<true> splits the sixteen Q heads of a KV head
// over four workgroups of four waves, so every workgroup re-reads the
// whole Q4 KV cache of its KV head; this kernel gives one workgroup all
// eight Q heads over a single KV head with eight waves (256 threads) and
// 32-key tiles, halving the global KV DRAM traffic. Each thread decodes
// exactly one KvGroup per tile (threads 0-127 the K groups, 128-255 the
// V groups) with one scale/offset read instead of the generic kernel's
// 40 LoadPair passes re-reading each group's scale and offset 16-32x.
// The 66-half2 strides keep the fragment reads and the 44-half
// probability rows clear of LDS bank conflicts.
__global__ void FastGlobalFlashPrefill128(
    const float* __restrict__ q, const KvGroup* __restrict__ k,
    const KvGroup* __restrict__ v, float* __restrict__ out,
    std::size_t rows, std::size_t start, std::size_t window, float scale,
    std::size_t kv_capacity, const std::size_t* d_start = nullptr) {
  // Phase 13B-2: d_start reads the first position of a captured graph
  // round from the device; the launch-time start applies when it is null.
  const std::size_t s = d_start ? *d_start : start;
  __shared__ __half2 keyTile[32][66];
  __shared__ __half2 valTile[32][66];
  __shared__ __half2 queryTile[8][16][66];
  __shared__ __half probTile[8][16][44];
  const unsigned tid = threadIdx.x;
  const unsigned wave = tid >> 5;
  const unsigned lane = tid & 31;
  const unsigned n = lane & 15;
  const unsigned halfId = lane >> 4;
  const std::size_t row0 = std::size_t(blockIdx.x) * 16;
  const std::size_t head = std::size_t(blockIdx.y) * 8 + wave;
  // The 16:1 GQA split pairs two workgroups of eight heads per KV head.
  const unsigned kv = blockIdx.y >> 1;
  const std::size_t lastRow = rows - 1 < row0 + 15 ? rows - 1 : row0 + 15;
  const std::size_t lastKey = s + lastRow;
  const std::size_t firstKey = gguf_plan::FirstKey(s + row0, window);
  // This lane's eight fragment rows: position, window left edge, validity.
  std::size_t pos[8], first[8];
  bool live[8];
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    const std::size_t row = row0 + 2 * i + halfId;
    pos[i] = s + row;
    first[i] = gguf_plan::FirstKey(pos[i], window);
    live[i] = row < rows;
  }
  f32x8 acc[8];
  float m[8], sum[8];
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    m[i] = -INFINITY;
    sum[i] = 0.F;
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) acc[i][j] = 0.F;
  }
  // Q rounds to binary16 once per workgroup: eight waves x sixteen rows
  // x 128 halves, so the 256 threads load 64 halves each.
#pragma unroll
  for (unsigned h = 0; h < 8; ++h) {
    const std::size_t base = (std::size_t(blockIdx.y) * 8 + h) * 128;
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
      const unsigned i = tid + 256 * j;
      const std::size_t row = row0 + (i >> 7);
      const std::size_t safe = row < rows ? row : rows - 1;
      reinterpret_cast<__half*>(&queryTile[h][i >> 7][0])[i & 127] =
          __float2half(q[safe * 4096 + base + (i & 127)]);
    }
  }
  __syncthreads();
  for (std::size_t tile = firstKey; tile <= lastKey; tile += 32) {
    // The 32 x 128 K and V tiles of this KV head: 32 keys x four
    // KvGroups each, 128 groups per side. Tail keys clamp to the last
    // valid key so the ring never reads past the cache; the mask below
    // drops them from the softmax anyway.
    if (tid < 128) {
      const unsigned key = tid >> 2;
      const unsigned grp = tid & 3;
      const std::size_t loaded = tile + key < lastKey ? tile + key : lastKey;
      const std::size_t slot = kv_capacity ? loaded % kv_capacity : loaded;
      const auto& group = k[slot * 8 + kv * 4 + grp];
      const float d = __half2float(group.scale);
      const float z = __half2float(group.offset);
      __half2* dst = &keyTile[key][grp * 16];
#pragma unroll
      for (unsigned p = 0; p < 16; ++p) {
        const unsigned byte = group.pairs[p];
        dst[p] =
            __floats2half2_rn(((byte & 15u) + z) * d, ((byte >> 4u) + z) * d);
      }
    } else {
      const unsigned vi = tid - 128;
      const unsigned key = vi >> 2;
      const unsigned grp = vi & 3;
      const std::size_t loaded = tile + key < lastKey ? tile + key : lastKey;
      const std::size_t slot = kv_capacity ? loaded % kv_capacity : loaded;
      const auto& group = v[slot * 8 + kv * 4 + grp];
      const float d = __half2float(group.scale);
      const float z = __half2float(group.offset);
      __half2* dst = &valTile[key][grp * 16];
#pragma unroll
      for (unsigned p = 0; p < 16; ++p) {
        const unsigned byte = group.pairs[p];
        dst[p] =
            __floats2half2_rn(((byte & 15u) + z) * d, ((byte >> 4u) + z) * d);
      }
    }
    __syncthreads();
    // S = Q @ K^T for one head: 16 rows x 32 keys over 128 dims.
    f32x8 score[2];
#pragma unroll
    for (unsigned nt = 0; nt < 2; ++nt)
#pragma unroll
      for (unsigned j = 0; j < 8; ++j) score[nt][j] = 0.F;
#pragma unroll
    for (unsigned kt = 0; kt < 8; ++kt) {
      const f16x16 a = WmmaRow(&queryTile[wave][n][kt * 8]);
#pragma unroll
      for (unsigned nt = 0; nt < 2; ++nt) {
        const f16x16 b = WmmaRow(&keyTile[nt * 16 + n][kt * 8]);
        score[nt] =
            __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, score[nt]);
      }
    }
    // Causal and sliding-window masks, then the FP32 online softmax over
    // the tile's 32 keys. The fragment row of lane (n, halfId) is 2*i +
    // halfId; the xor tree below stays inside the lane's half-wave.
    float s[2][8], rowMax[8], alpha[8], rowSum[8];
#pragma unroll
    for (unsigned nt = 0; nt < 2; ++nt)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const std::size_t key = tile + nt * 16 + n;
        const bool ok = live[i] && key <= pos[i] && key >= first[i];
        s[nt][i] = ok ? score[nt][i] * scale : -INFINITY;
      }
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) rowMax[i] = fmaxf(s[0][i], s[1][i]);
#pragma unroll
    for (unsigned mask = 1; mask <= 8; mask <<= 1)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i)
        rowMax[i] = fmaxf(rowMax[i], __shfl_xor(rowMax[i], mask, 32));
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      float next = fmaxf(m[i], rowMax[i]);
      // A fully masked tail row keeps the state finite; it is never read.
      if (next == -INFINITY) next = 0.F;
      alpha[i] = expf(m[i] - next);
      m[i] = next;
      rowSum[i] = 0.F;
#pragma unroll
      for (unsigned nt = 0; nt < 2; ++nt) {
        const float p = expf(s[nt][i] - next);
        s[nt][i] = p;
        rowSum[i] += p;
      }
    }
#pragma unroll
    for (unsigned mask = 1; mask <= 8; mask <<= 1)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i)
        rowSum[i] += __shfl_xor(rowSum[i], mask, 32);
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      sum[i] = sum[i] * alpha[i] + rowSum[i];
#pragma unroll
      for (unsigned nt = 0; nt < 8; ++nt) acc[nt][i] *= alpha[i];
    }
    // P @ V: the probabilities cross the wave through LDS as binary16.
    __half* prob = reinterpret_cast<__half*>(&probTile[wave][0][0]);
#pragma unroll
    for (unsigned nt = 0; nt < 2; ++nt)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i)
        prob[(2 * i + halfId) * 44 + nt * 16 + n] = __float2half(s[nt][i]);
    __syncthreads();
#pragma unroll
    for (unsigned kt = 0; kt < 2; ++kt) {
      const f16x16 a = WmmaRow(
          reinterpret_cast<const __half2*>(&probTile[wave][n][kt * 16]));
#pragma unroll
      for (unsigned nt = 0; nt < 8; ++nt) {
        f16x16 b;
        const unsigned col = nt * 8 + (n >> 1);
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
          const __half2 lo = valTile[kt * 16 + 2 * j][col];
          const __half2 hi = valTile[kt * 16 + 2 * j + 1][col];
          const __half_raw l0 = lo.x, l1 = lo.y, h0 = hi.x, h1 = hi.y;
          b[2 * j] = HalfBits(n & 1 ? l1.x : l0.x);
          b[2 * j + 1] = HalfBits(n & 1 ? h1.x : h0.x);
        }
        acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[nt]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    const std::size_t row = row0 + 2 * i + halfId;
    if (row >= rows)
      continue;
    const std::size_t base = row * 4096 + head * 128 + n;
#pragma unroll
    for (unsigned nt = 0; nt < 8; ++nt)
      out[base + nt * 16] = acc[nt][i] / sum[i];
  }
}
// Phase 15A: the split counts the dispatchers wire for the rows 6..16
// verification rounds, chosen by the phase15a_attn_splitk_parity
// microbenchmark on gfx1151 (global Q4 KV at start 512..32768, SWA FP16
// window 2048 at start 5650, rows 6..16).
// Measured winners: 8 global splits win every (rows, start) regime (2.7x
// at 512, 4.9x at 5650, 5.1x at 32768 over the 4-workgroup prefill kernel);
// 4 SWA splits win every regime (3.1x over the 8-workgroup prefill kernel).
// 16/32 global and 8/16 SWA splits only add merge overhead past 32 workgroups
// on the 20 CUs. Every measured (rows, regime) improves, so no fallback to
// the original kernels is wired.
constexpr unsigned kBestGlobalSplits = 8;
constexpr unsigned kBestSwaSplits = 4;
// Phase 15C: the draft split-K winner for the rows 6..16 DFlash proposal
// block over the eight-KV-head FP16 window cache (window 2048, ring
// 2112). Microbenchmark on gfx1151 against ParallelAttention128<4, true>
// (rows 6, 9, 16 at start 32, 512, 2048, 5650): 4 splits win every regime
// (1.18x-2.43x at 32, 1.85x-3.63x at 512, 2.31x-4.65x at 2048,
// 2.15x-4.67x at 5650); 2 splits win nowhere and 8 only adds merge
// overhead past 64 workgroups on the 20 CUs. Every measured (rows, start)
// improves, so the draft route never falls back to the per-row kernel.
constexpr unsigned kBestDraftSplits = 4;

// Phase 15A: the split-K twin of FastGlobalFlashPrefill128 for the rows
// 6..16 verification rounds. The prefill kernel gives one workgroup a
// 16-row block of eight Q heads over one KV head; at rows <= 16 that is
// four workgroups over the whole GPU, leaving ~90% of the CUs idle on the
// global Q4 KV layers. This kernel keeps the same 16-row block and
// eight-head workgroup but cuts the 32-key tile loop into Splits
// contiguous ranges (blockIdx.z), so 4 * Splits workgroups share the
// block's KV DRAM traffic. Every split publishes its partial (m, sum,
// acc[128]) per (row, head) into split_scratch and MergeGlobalSplits
// folds the partials exactly. A split whose tile range is empty publishes
// the identity state (m = -inf, sum = 0, acc = 0) -- it must still write
// its slot, or the merge would read stale scratch -- and a tile fully
// masked for a row leaves that row's state completely untouched, so the
// merge weights the partial with expf(-inf) = 0. The only difference to
// the prefill kernel is the fold order of the online softmax.
template<unsigned Splits = 16>
__global__ void FastGlobalFlashPrefillSplitK(
    const float* __restrict__ q, const KvGroup* __restrict__ k,
    const KvGroup* __restrict__ v, std::size_t rows, std::size_t start,
    std::size_t window, float scale, std::size_t kv_capacity,
    const std::size_t* d_start, float* __restrict__ split_scratch) {
  // Phase 13B-2: d_start reads the first position of a captured graph
  // round from the device; the launch-time start applies when it is null.
  const std::size_t s = d_start ? *d_start : start;
  __shared__ __half2 keyTile[32][66];
  __shared__ __half2 valTile[32][66];
  __shared__ __half2 queryTile[8][16][66];
  __shared__ __half probTile[8][16][44];
  const unsigned tid = threadIdx.x;
  const unsigned wave = tid >> 5;
  const unsigned lane = tid & 31;
  const unsigned n = lane & 15;
  const unsigned halfId = lane >> 4;
  const std::size_t row0 = std::size_t(blockIdx.x) * 16;
  const std::size_t head = std::size_t(blockIdx.y) * 8 + wave;
  // The 16:1 GQA split pairs two workgroups of eight heads per KV head.
  const unsigned kv = blockIdx.y >> 1;
  const std::size_t lastRow = rows - 1 < row0 + 15 ? rows - 1 : row0 + 15;
  const std::size_t lastKey = s + lastRow;
  const std::size_t firstKey = gguf_plan::FirstKey(s + row0, window);
  const unsigned split = blockIdx.z;
  // This split's contiguous share of the block's 32-key tiles.
  const std::size_t total_tiles =
      lastKey >= firstKey ? (lastKey - firstKey) / 32 + 1 : 0;
  const std::size_t t_begin = (total_tiles * split) / Splits;
  const std::size_t t_end = (total_tiles * (split + 1)) / Splits;
  // This lane's eight fragment rows: position, window left edge, validity.
  std::size_t pos[8], first[8];
  bool live[8];
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    const std::size_t row = row0 + 2 * i + halfId;
    pos[i] = s + row;
    first[i] = gguf_plan::FirstKey(pos[i], window);
    live[i] = row < rows;
  }
  f32x8 acc[8];
  float m[8], sum[8];
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    m[i] = -INFINITY;
    sum[i] = 0.F;
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) acc[i][j] = 0.F;
  }
  // Q rounds to binary16 once per workgroup: eight waves x sixteen rows
  // x 128 halves, so the 256 threads load 64 halves each.
#pragma unroll
  for (unsigned h = 0; h < 8; ++h) {
    const std::size_t base = (std::size_t(blockIdx.y) * 8 + h) * 128;
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
      const unsigned i = tid + 256 * j;
      const std::size_t row = row0 + (i >> 7);
      const std::size_t safe = row < rows ? row : rows - 1;
      reinterpret_cast<__half*>(&queryTile[h][i >> 7][0])[i & 127] =
          __float2half(q[safe * 4096 + base + (i & 127)]);
    }
  }
  __syncthreads();
  for (std::size_t ti = t_begin; ti < t_end; ++ti) {
    const std::size_t tile = firstKey + ti * 32;
    // The 32 x 128 K and V tiles of this KV head: 32 keys x four
    // KvGroups each, 128 groups per side. Tail keys clamp to the last
    // valid key so the ring never reads past the cache; the mask below
    // drops them from the softmax anyway.
    if (tid < 128) {
      const unsigned key = tid >> 2;
      const unsigned grp = tid & 3;
      const std::size_t loaded = tile + key < lastKey ? tile + key : lastKey;
      const std::size_t slot = kv_capacity ? loaded % kv_capacity : loaded;
      const auto& group = k[slot * 8 + kv * 4 + grp];
      const float d = __half2float(group.scale);
      const float z = __half2float(group.offset);
      __half2* dst = &keyTile[key][grp * 16];
#pragma unroll
      for (unsigned p = 0; p < 16; ++p) {
        const unsigned byte = group.pairs[p];
        dst[p] =
            __floats2half2_rn(((byte & 15u) + z) * d, ((byte >> 4u) + z) * d);
      }
    } else {
      const unsigned vi = tid - 128;
      const unsigned key = vi >> 2;
      const unsigned grp = vi & 3;
      const std::size_t loaded = tile + key < lastKey ? tile + key : lastKey;
      const std::size_t slot = kv_capacity ? loaded % kv_capacity : loaded;
      const auto& group = v[slot * 8 + kv * 4 + grp];
      const float d = __half2float(group.scale);
      const float z = __half2float(group.offset);
      __half2* dst = &valTile[key][grp * 16];
#pragma unroll
      for (unsigned p = 0; p < 16; ++p) {
        const unsigned byte = group.pairs[p];
        dst[p] =
            __floats2half2_rn(((byte & 15u) + z) * d, ((byte >> 4u) + z) * d);
      }
    }
    __syncthreads();
    // S = Q @ K^T for one head: 16 rows x 32 keys over 128 dims.
    f32x8 score[2];
#pragma unroll
    for (unsigned nt = 0; nt < 2; ++nt)
#pragma unroll
      for (unsigned j = 0; j < 8; ++j) score[nt][j] = 0.F;
#pragma unroll
    for (unsigned kt = 0; kt < 8; ++kt) {
      const f16x16 a = WmmaRow(&queryTile[wave][n][kt * 8]);
#pragma unroll
      for (unsigned nt = 0; nt < 2; ++nt) {
        const f16x16 b = WmmaRow(&keyTile[nt * 16 + n][kt * 8]);
        score[nt] =
            __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, score[nt]);
      }
    }
    // Causal and sliding-window masks, then the FP32 online softmax over
    // the tile's 32 keys. The fragment row of lane (n, halfId) is 2*i +
    // halfId; the xor tree below stays inside the lane's half-wave.
    float s[2][8], rowMax[8], alpha[8], rowSum[8];
#pragma unroll
    for (unsigned nt = 0; nt < 2; ++nt)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const std::size_t key = tile + nt * 16 + n;
        const bool ok = live[i] && key <= pos[i] && key >= first[i];
        s[nt][i] = ok ? score[nt][i] * scale : -INFINITY;
      }
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) rowMax[i] = fmaxf(s[0][i], s[1][i]);
#pragma unroll
    for (unsigned mask = 1; mask <= 8; mask <<= 1)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i)
        rowMax[i] = fmaxf(rowMax[i], __shfl_xor(rowMax[i], mask, 32));
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      // Phase 15A: a tile fully masked for this row must not move the
      // partial state -- rescaling by expf(-inf - 0) = 0 would fold the
      // row's earlier partials away. The masked scores still feed exact
      // zeros into the probability exchange below.
      if (rowMax[i] == -INFINITY) {
        alpha[i] = 0.F;
        rowSum[i] = 0.F;
#pragma unroll
        for (unsigned nt = 0; nt < 2; ++nt) s[nt][i] = 0.F;
        continue;
      }
      const float next = fmaxf(m[i], rowMax[i]);
      alpha[i] = m[i] == -INFINITY ? 0.F : expf(m[i] - next);
      m[i] = next;
      rowSum[i] = 0.F;
#pragma unroll
      for (unsigned nt = 0; nt < 2; ++nt) {
        const float p = expf(s[nt][i] - next);
        s[nt][i] = p;
        rowSum[i] += p;
      }
    }
#pragma unroll
    for (unsigned mask = 1; mask <= 8; mask <<= 1)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i)
        rowSum[i] += __shfl_xor(rowSum[i], mask, 32);
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      if (rowMax[i] == -INFINITY)
        continue;  // The state above stayed untouched for this row.
      sum[i] = sum[i] * alpha[i] + rowSum[i];
#pragma unroll
      for (unsigned nt = 0; nt < 8; ++nt) acc[nt][i] *= alpha[i];
    }
    // P @ V: the probabilities cross the wave through LDS as binary16.
    __half* prob = reinterpret_cast<__half*>(&probTile[wave][0][0]);
#pragma unroll
    for (unsigned nt = 0; nt < 2; ++nt)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i)
        prob[(2 * i + halfId) * 44 + nt * 16 + n] = __float2half(s[nt][i]);
    __syncthreads();
#pragma unroll
    for (unsigned kt = 0; kt < 2; ++kt) {
      const f16x16 a = WmmaRow(
          reinterpret_cast<const __half2*>(&probTile[wave][n][kt * 16]));
#pragma unroll
      for (unsigned nt = 0; nt < 8; ++nt) {
        f16x16 b;
        const unsigned col = nt * 8 + (n >> 1);
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
          const __half2 lo = valTile[kt * 16 + 2 * j][col];
          const __half2 hi = valTile[kt * 16 + 2 * j + 1][col];
          const __half_raw l0 = lo.x, l1 = lo.y, h0 = hi.x, h1 = hi.y;
          b[2 * j] = HalfBits(n & 1 ? l1.x : l0.x);
          b[2 * j + 1] = HalfBits(n & 1 ? h1.x : h0.x);
        }
        acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[nt]);
      }
    }
    __syncthreads();
  }
  // Epilogue: publish this split's partial state per (row, head). An empty
  // split publishes the identity (m = -inf, sum = 0, acc = 0) through the
  // same path; MergeGlobalSplits weights it with expf(-inf) = 0.
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    const std::size_t row = row0 + 2 * i + halfId;
    if (row >= rows)
      continue;
    float* slot = split_scratch +
                  ((row * 32 + head) * Splits + split) * kGqaSplitWords;
    if (n == 0) {
      slot[0] = m[i];
      slot[1] = sum[i];
    }
#pragma unroll
    for (unsigned nt = 0; nt < 8; ++nt) slot[2 + nt * 16 + n] = acc[nt][i];
  }
}

// Phase 15A: the split-K twin of FlashPrefillAttention128<false> for the
// rows 6..16 verification rounds over the sliding-window FP16 layers. The
// prefill kernel gives one workgroup a 16-row block of four Q heads over
// one KV head; at rows <= 16 that is eight workgroups over the whole GPU
// on the SWA layers. This kernel keeps the same block and four-head
// workgroup but cuts the 64-key tile loop into Splits contiguous ranges
// (blockIdx.z), so 8 * Splits workgroups share the tiles. The partial
// state, the empty-split identity and the fully masked tile rule are the
// FastGlobalFlashPrefillSplitK ones; MergeGlobalSplits folds the partials.
template<unsigned Splits = 8, bool Draft = false>
__global__ void FlashPrefillAttention128SplitK(
    const float* __restrict__ q, const __half2* __restrict__ k,
    const __half2* __restrict__ v, std::size_t rows, std::size_t start,
    std::size_t window, float scale, std::size_t kv_capacity,
    const std::size_t* d_start, float* __restrict__ split_scratch,
    std::size_t block_end = 0) {
  // Phase 13B-2: d_start reads the first position of a captured graph
  // round from the device; the launch-time start applies when it is null.
  const std::size_t s = d_start ? *d_start : start;
  // 132 halves per K/V/Q row and 76 per probability row keep the fragment
  // loads and the P exchange clear of LDS bank conflicts.
  __shared__ __half2 keyTile[64][66];
  __shared__ __half2 valTile[64][66];
  __shared__ __half2 queryTile[4][16][66];
  __shared__ __half probTile[4][16][76];
  const unsigned tid = threadIdx.x;
  const unsigned wave = tid >> 5;
  const unsigned lane = tid & 31;
  const unsigned n = lane & 15;
  const unsigned halfId = lane >> 4;
  const std::size_t row0 = std::size_t(blockIdx.x) * 16;
  const std::size_t head = std::size_t(blockIdx.y) * 4 + wave;
  // Phase 15C: the DFlash draft has eight KV heads of 32 query heads --
  // four waves per KV head -- so blockIdx.y is the KV head itself; the
  // two-KV-head target keeps the four-blocks-per-KV-head mapping.
  constexpr unsigned kKvHeads = Draft ? 8 : 2;
  const unsigned kv = Draft ? blockIdx.y : (blockIdx.y >> 2);
  const std::size_t lastRow = rows - 1 < row0 + 15 ? rows - 1 : row0 + 15;
  // Phase 15C: inside a DFlash proposal block the attention is noncausal
  // -- every draft row attends up to the block's last key (block_end,
  // relative to s with d_start, absolute without). The target route keeps
  // the causal per-row edge.
  const std::size_t lastKey =
      Draft ? (d_start ? s + block_end : block_end) : (s + lastRow);
  const std::size_t firstKey = gguf_plan::FirstKey(s + row0, window);
  const unsigned split = blockIdx.z;
  // This split's contiguous share of the block's 64-key tiles.
  const std::size_t total_tiles =
      lastKey >= firstKey ? (lastKey - firstKey) / 64 + 1 : 0;
  const std::size_t t_begin = (total_tiles * split) / Splits;
  const std::size_t t_end = (total_tiles * (split + 1)) / Splits;
  // This lane's eight fragment rows: position, window left edge, validity.
  std::size_t pos[8], first[8];
  bool live[8];
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    const std::size_t row = row0 + 2 * i + halfId;
    // Phase 15C: draft rows share the block's right edge (noncausal
    // within the proposal block); the left window edge still tracks each
    // draft row's own position s + row.
    pos[i] = Draft ? lastKey : (s + row);
    first[i] = gguf_plan::FirstKey(s + row, window);
    live[i] = row < rows;
  }
  f32x8 acc[8];
  float m[8], sum[8];
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    m[i] = -INFINITY;
    sum[i] = 0.F;
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) acc[i][j] = 0.F;
  }
  // Q rounds to binary16 once per workgroup; the four waves share one KV
  // head, hence the K/V tiles loaded per key tile below.
#pragma unroll
  for (unsigned h = 0; h < 4; ++h) {
    const std::size_t base = (std::size_t(blockIdx.y) * 4 + h) * 128;
#pragma unroll
    for (unsigned j = 0; j < 16; ++j) {
      const unsigned i = tid + 128 * j;
      const std::size_t row = row0 + (i >> 7);
      const std::size_t safe = row < rows ? row : rows - 1;
      reinterpret_cast<__half*>(&queryTile[h][i >> 7][0])[i & 127] =
          __float2half(q[safe * 4096 + base + (i & 127)]);
    }
  }
  __syncthreads();
  for (std::size_t ti = t_begin; ti < t_end; ++ti) {
    const std::size_t tile = firstKey + ti * 64;
    // The 64 x 128 K and V tiles of this KV head, loaded once per tile.
    // Tail keys clamp to the last valid key so the ring never reads past
    // the cache; the mask below drops them from the softmax anyway.
#pragma unroll
    for (unsigned pass = 0; pass < 8; ++pass) {
      const unsigned g = tid + 128 * pass;
      const unsigned key = g >> 4;
      const unsigned c8 = g & 15;
      const std::size_t loaded = tile + key < lastKey ? tile + key : lastKey;
      const std::size_t slot = kv_capacity ? loaded % kv_capacity : loaded;
      __half2* dst = &keyTile[key][c8 * 4];
      const std::size_t base = KeyOffset<Draft>(slot, kv * 128 + c8 * 8) / 2;
#pragma unroll
      for (unsigned j = 0; j < 4; ++j) dst[j] = k[base + j];
    }
#pragma unroll 8
    for (unsigned pass = 0; pass < 32; ++pass) {
      const unsigned h2 = tid + 128 * pass;
      const unsigned key = h2 >> 6;
      const std::size_t loaded = tile + key < lastKey ? tile + key : lastKey;
      const std::size_t slot = kv_capacity ? loaded % kv_capacity : loaded;
      valTile[key][h2 & 63] =
          v[slot * (kKvHeads * 64) + kv * 64 + (h2 & 63)];
    }
    __syncthreads();
    // S = Q @ K^T for one head: 16 rows x 64 keys over 128 dims.
    f32x8 score[4];
#pragma unroll
    for (unsigned nt = 0; nt < 4; ++nt)
#pragma unroll
      for (unsigned j = 0; j < 8; ++j) score[nt][j] = 0.F;
#pragma unroll
    for (unsigned kt = 0; kt < 8; ++kt) {
      const f16x16 a = WmmaRow(&queryTile[wave][n][kt * 8]);
#pragma unroll
      for (unsigned nt = 0; nt < 4; ++nt) {
        const f16x16 b = WmmaRow(&keyTile[nt * 16 + n][kt * 8]);
        score[nt] =
            __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, score[nt]);
      }
    }
    // Causal and sliding-window masks, then the FP32 online softmax over
    // the tile's 64 keys. The fragment row of lane (n, halfId) is 2*i +
    // halfId; the xor tree below stays inside the lane's half-wave.
    float s[4][8], rowMax[8], alpha[8], rowSum[8];
#pragma unroll
    for (unsigned nt = 0; nt < 4; ++nt)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const std::size_t key = tile + nt * 16 + n;
        const bool ok = live[i] && key <= pos[i] && key >= first[i];
        s[nt][i] = ok ? score[nt][i] * scale : -INFINITY;
      }
#pragma unroll
    for (unsigned i = 0; i < 8; ++i)
      rowMax[i] = fmaxf(fmaxf(s[0][i], s[1][i]), fmaxf(s[2][i], s[3][i]));
#pragma unroll
    for (unsigned mask = 1; mask <= 8; mask <<= 1)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i)
        rowMax[i] = fmaxf(rowMax[i], __shfl_xor(rowMax[i], mask, 32));
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      // Phase 15A: a tile fully masked for this row must not move the
      // partial state; the masked scores still feed exact zeros into the
      // probability exchange below.
      if (rowMax[i] == -INFINITY) {
        alpha[i] = 0.F;
        rowSum[i] = 0.F;
#pragma unroll
        for (unsigned nt = 0; nt < 4; ++nt) s[nt][i] = 0.F;
        continue;
      }
      const float next = fmaxf(m[i], rowMax[i]);
      alpha[i] = m[i] == -INFINITY ? 0.F : expf(m[i] - next);
      m[i] = next;
      rowSum[i] = 0.F;
#pragma unroll
      for (unsigned nt = 0; nt < 4; ++nt) {
        const float p = expf(s[nt][i] - next);
        s[nt][i] = p;
        rowSum[i] += p;
      }
    }
#pragma unroll
    for (unsigned mask = 1; mask <= 8; mask <<= 1)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i)
        rowSum[i] += __shfl_xor(rowSum[i], mask, 32);
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      if (rowMax[i] == -INFINITY)
        continue;  // The state above stayed untouched for this row.
      sum[i] = sum[i] * alpha[i] + rowSum[i];
#pragma unroll
      for (unsigned nt = 0; nt < 8; ++nt) acc[nt][i] *= alpha[i];
    }
    // P @ V: the probabilities cross the wave through LDS as binary16.
    __half* prob = reinterpret_cast<__half*>(&probTile[wave][0][0]);
#pragma unroll
    for (unsigned nt = 0; nt < 4; ++nt)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i)
        prob[(2 * i + halfId) * 76 + nt * 16 + n] = __float2half(s[nt][i]);
    __syncthreads();
#pragma unroll
    for (unsigned kt = 0; kt < 4; ++kt) {
      const f16x16 a = WmmaRow(
          reinterpret_cast<const __half2*>(&probTile[wave][n][kt * 16]));
#pragma unroll
      for (unsigned nt = 0; nt < 8; ++nt) {
        f16x16 b;
        const unsigned col = nt * 8 + (n >> 1);
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
          const __half2 lo = valTile[kt * 16 + 2 * j][col];
          const __half2 hi = valTile[kt * 16 + 2 * j + 1][col];
          const __half_raw l0 = lo.x, l1 = lo.y, h0 = hi.x, h1 = hi.y;
          b[2 * j] = HalfBits(n & 1 ? l1.x : l0.x);
          b[2 * j + 1] = HalfBits(n & 1 ? h1.x : h0.x);
        }
        acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[nt]);
      }
    }
    __syncthreads();
  }
  // Epilogue: publish this split's partial state per (row, head), exactly
  // as FastGlobalFlashPrefillSplitK does for the global layers.
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    const std::size_t row = row0 + 2 * i + halfId;
    if (row >= rows)
      continue;
    float* slot = split_scratch +
                  ((row * 32 + head) * Splits + split) * kGqaSplitWords;
    if (n == 0) {
      slot[0] = m[i];
      slot[1] = sum[i];
    }
#pragma unroll
    for (unsigned nt = 0; nt < 8; ++nt) slot[2 + nt * 16 + n] = acc[nt][i];
  }
}

__global__ void PackGlobalKv(const float* k, const float* v, KvGroup* keys,
                             KvGroup* values, std::size_t start,
                             const std::size_t* d_start = nullptr) {
  // Phase 13B-2: d_start reads the first position of a captured graph
  // round from the device; the launch-time start applies when it is null.
  const std::size_t s = d_start ? *d_start : start;
  const unsigned lane = threadIdx.x % 32;
  const unsigned group = blockIdx.x * 8 + threadIdx.x / 32;
  const float x = (blockIdx.y ? v : k)[group * 32 + lane];
  float low = x, high = x;
#pragma unroll
  for (int step = 16; step > 0; step >>= 1) {
    low = fminf(low, __shfl_xor(low, step, 32));
    high = fmaxf(high, __shfl_xor(high, step, 32));
  }
  const float span = high > low ? high - low : fabsf(high);
  __half d = __float2half_rn(fmaxf(span / 15.F, 0x1p-24F));
  __half z = __float2half_rn(low / __half2float(d));
  // A nearly constant, nonzero row can exceed the FP16 offset range.
  // Widen the scale only if the usual offset cannot be represented.
  if (!isfinite(__half2float(z))) {
    d = __float2half_rn(fmaxf(fabsf(low) * 0x1p-15F, 0x1p-24F));
    z = __float2half_rn(low / __half2float(d));
  }
  auto& out = (blockIdx.y ? values : keys)[s * 8 + group];
  const int code = __float2int_rn(x / __half2float(d) - __half2float(z));
  const int nibble = min(15, max(0, code));
  const int other = __shfl_xor(nibble, 1, 32);
  if (!lane) {
    out.scale = d;
    out.offset = z;
  }
  if (!(lane & 1))
    out.pairs[lane / 2] = static_cast<unsigned char>(nibble | (other << 4));
}

// Phase 5: exact per-block key bounds. One work-item per dimension of one
// KV head (blockIdx.y) of one 64-key block (first_block + blockIdx.x): it
// unpacks every key of the block straight from the packed cache -- the
// same binary16 values LoadPair feeds the attention kernels -- and stores
// the exact per-dimension minimum and maximum. Recomputing from the cache
// (never from the input rows) means DFlash-2 rollbacks and truncations
// that rewrite a shorter prefix cannot leave a stale bound behind. Layout
// of one block (plan::kGlobalBlockBoundBytes = 1024 bytes = 512 halves):
// [kv 0: min 128 | max 128][kv 1: min 128 | max 128].
__device__ void UpdateGlobalKeyBoundsBlock(const KvGroup* keys,
                                           __half* key_bounds,
                                           unsigned block,
                                           std::size_t total_keys) {
  const unsigned kv = blockIdx.y;
  const std::size_t begin = std::size_t(block) * gguf_plan::kGlobalBlockTokens;
  const std::size_t stop =
      total_keys < begin + gguf_plan::kGlobalBlockTokens
          ? total_keys
          : begin + gguf_plan::kGlobalBlockTokens;
  const unsigned d = threadIdx.x;  // one of the 128 dimensions
  // The unpacked values are already binary16, so the min and max are exact
  // halves and __float2half_rn is the identity on them.
  float low = stop > begin ? INFINITY : 0.F;
  float high = stop > begin ? -INFINITY : 0.F;
  for (std::size_t key = begin; key < stop; ++key) {
    const auto pair = LoadPair(keys, key * 128 + kv * 64 + (d >> 1));
    const float value = (d & 1) ? __half2float(pair.y) : __half2float(pair.x);
    low = fminf(low, value);
    high = fmaxf(high, value);
  }
  auto* bounds = key_bounds +
                 std::size_t(block) *
                     (gguf_plan::kGlobalBlockBoundBytes / sizeof(__half));
  bounds[kv * 256 + d] = __float2half_rn(low);
  bounds[kv * 256 + 128 + d] = __float2half_rn(high);
}

__global__ void UpdateGlobalKeyBounds(const KvGroup* keys, __half* key_bounds,
                                      unsigned first_block,
                                      std::size_t total_keys) {
  UpdateGlobalKeyBoundsBlock(keys, key_bounds, first_block + blockIdx.x,
                             total_keys);
}

// Phase 13B-2: the same refresh with the first position read from `d_start`
// (a device size_t) inside the kernel. rows <= 16 <= kGlobalBlockTokens
// spans at most two consecutive blocks, so the fixed dim3(2, 2) launch
// covers every round: a work-item beyond the last touched block returns.
__global__ void UpdateGlobalKeyBoundsFromPtr(const KvGroup* keys,
                                             __half* key_bounds,
                                             std::size_t rows,
                                             const std::size_t* d_start) {
  const std::size_t s = *d_start;
  const std::size_t total = s + rows;
  const unsigned first_block =
      static_cast<unsigned>(s / gguf_plan::kGlobalBlockTokens);
  const unsigned last_block =
      static_cast<unsigned>((total - 1) / gguf_plan::kGlobalBlockTokens);
  if (blockIdx.x > last_block - first_block)
    return;
  UpdateGlobalKeyBoundsBlock(keys, key_bounds, first_block + blockIdx.x,
                             total);
}

template<bool Draft, bool Tiled = false, class Cache>
__global__ void Attention128Kernel(const float* q, const Cache* k,
                                   const Cache* v, float* out,
                                   std::size_t start, std::size_t window,
                                   float scale, std::size_t block_end,
                                   std::size_t kv_capacity) {
  extern __shared__ float storage[];
  auto* keys = reinterpret_cast<__half2*>(storage);
  __shared__ float query[128], scores[kTile], probabilities[kTile];
  const unsigned t = threadIdx.x;
  const std::size_t offset = (std::size_t(blockIdx.x) * 32 + blockIdx.y) * 128;
  const std::size_t position = start + blockIdx.x;
  const std::size_t first = gguf_plan::FirstKey(position, window);
  // Draft queries see the full block. Its left edge still moves per query.
  const std::size_t last = Draft ? block_end : position;
  constexpr unsigned kv_heads = Draft ? 8 : 2;
  constexpr unsigned stride = kv_heads * 64;
  const unsigned head = blockIdx.y / (32 / kv_heads);
  query[t] = q[offset + t];
  query[t + 64] = q[offset + t + 64];
  if constexpr (Tiled)
    __syncthreads();
  float m = -INFINITY, sum = 0, acc0 = 0, acc1 = 0;
  for (std::size_t tile = first; tile <= last; tile += kTile) {
    const std::size_t count =
        last + 1 - tile < kTile ? last + 1 - tile : kTile;
    if constexpr (!Tiled) {
#pragma unroll 8
      for (unsigned i = 0; i < count; ++i) {
        const std::size_t slot =
            kv_capacity ? (tile + i) % kv_capacity : tile + i;
        keys[i * kKeyStride + t] = LoadPair(k, slot * stride + head * 64 + t);
      }
      __syncthreads();
    }
    float s = -INFINITY;
    if (t < count) {
      float dot = 0;
#pragma clang loop unroll_count(Tiled ? 16 : 8)
      for (unsigned d = 0; d < 64; ++d) {
        __half2 packed;
        if constexpr (Tiled) {
          const std::size_t slot =
              kv_capacity ? (tile + t) % kv_capacity : tile + t;
          const auto index = KeyOffset<Draft>(slot, head * 128 + 2 * d);
          packed = k[index / 2];
        } else {
          packed = keys[t * kKeyStride + d];
        }
        const float2 pair = __half22float2(packed);
        dot += query[2 * d] * pair.x;
        dot += query[2 * d + 1] * pair.y;
      }
      s = dot * scale;
    }
    scores[t] = s;
    __syncthreads();
    const float next = fmaxf(m, ReduceTile<true>(scores, t % 32));
    probabilities[t] = t < count ? expf(s - next) : 0.F;
    __syncthreads();
    const float alpha = expf(m - next);
    sum = sum * alpha + ReduceTile<false>(probabilities, t % 32);
    float weighted0 = 0, weighted1 = 0;
#pragma unroll 8
    for (unsigned i = 0; i < count; ++i) {
      const std::size_t slot =
          kv_capacity ? (tile + i) % kv_capacity : tile + i;
      const float2 pair =
          __half22float2(LoadPair(v, slot * stride + head * 64 + t));
      weighted0 += probabilities[i] * pair.x;
      weighted1 += probabilities[i] * pair.y;
    }
    acc0 = acc0 * alpha + weighted0;
    acc1 = acc1 * alpha + weighted1;
    m = next;
    // Both waves finish consuming keys before the scores barrier. The next
    // tile cannot overwrite probabilities before its own scores barrier.
  }
  out[offset + 2 * t] = acc0 / sum;
  out[offset + 2 * t + 1] = acc1 / sum;
}

// Phase 3 decode route for the 13 NoPE global layers: same waves, same
// 'through' fold and same accumulation order as ParallelAttention128, so
// the result stays bit-exact with Attention128Kernel<false>; only the
// loads change, unpacking the linear Q4 KvGroup cache (2 KV heads, 8
// groups per slot, 4 groups per KV head, 16 pairs per group).
template<unsigned Tiles>
__global__ void ParallelGlobalAttention128(const float* __restrict__ q,
                                           const KvGroup* __restrict__ k,
                                           const KvGroup* __restrict__ v,
                                           float* __restrict__ out,
                                           std::size_t start,
                                           std::size_t window, float scale,
                                           std::size_t block_end,
                                           std::size_t kv_capacity,
                                           const std::size_t* d_start =
                                               nullptr) {
  static_assert(kTile == 64 && Tiles >= 2);
  (void)block_end;
  const unsigned lane = threadIdx.x % kTile;
  const unsigned group = threadIdx.x / kTile;
  const unsigned offset = (blockIdx.x * 32 + blockIdx.y) * 128;
  // Global layers: 2 KV heads, one linear slot stride of 128 half2s.
  const unsigned kv = blockIdx.y / 16;
  // Phase 13B-2: d_start reads the first position of a captured graph
  // round from the device; the launch-time start applies when it is null.
  const std::size_t base = d_start ? *d_start : start;
  const std::size_t position = base + blockIdx.x;
  const std::size_t first = gguf_plan::FirstKey(position, window);
  // Only the left edge moves; the global layers never take a block end.
  const std::size_t last = position;
  __shared__ float query[128], scores[Tiles][kTile], probs[Tiles][kTile];
  __shared__ float maxima[Tiles], totals[Tiles];
  __shared__ float weighted0[Tiles][kTile], weighted1[Tiles][kTile];
  if (threadIdx.x < 128)
    query[threadIdx.x] = q[offset + threadIdx.x];
  float m = -INFINITY, sum = 0, acc0 = 0, acc1 = 0;
  __syncthreads();
  for (std::size_t chunk = first; chunk <= last; chunk += kTile * Tiles) {
    const std::size_t tile = chunk + group * kTile;
    const std::size_t count =
        tile > last ? 0 : (last + 1 - tile < 64 ? last + 1 - tile : 64);
    float score = -INFINITY;
    if (lane < count) {
      const std::size_t slot =
          kv_capacity ? (tile + lane) % kv_capacity : tile + lane;
      float dot = 0;
#pragma unroll 16
      for (unsigned d = 0; d < 64; ++d) {
        const auto pair =
            __half22float2(LoadPair(k, slot * 128 + kv * 64 + d));
        dot += query[2 * d] * pair.x;
        dot += query[2 * d + 1] * pair.y;
      }
      score = dot * scale;
    }
    scores[group][lane] = score;
    __syncthreads();
    const float high = ReduceTile<true>(scores[group], lane % 32);
    if (!lane)
      maxima[group] = high;
    __syncthreads();
    float through = m;
#pragma unroll
    for (unsigned i = 0; i < Tiles; ++i)
      if (i <= group)
        through = fmaxf(through, maxima[i]);
    probs[group][lane] = lane < count ? expf(score - through) : 0.F;
    __syncthreads();
    const float mass = ReduceTile<false>(probs[group], lane % 32);
    if (!lane)
      totals[group] = mass;
    float x = 0, y = 0;
#pragma unroll 16
    for (unsigned i = 0; i < count; ++i) {
      const std::size_t slot =
          kv_capacity ? (tile + i) % kv_capacity : tile + i;
      const auto pair =
          __half22float2(LoadPair(v, slot * 128 + kv * 64 + lane));
      x += probs[group][i] * pair.x;
      y += probs[group][i] * pair.y;
    }
    weighted0[group][lane] = x;
    weighted1[group][lane] = y;
    __syncthreads();
    // Inactive tail groups have maximum -inf and zero mass. The next
    // scores barrier protects these arrays until the fold is complete.
#pragma unroll
    for (unsigned i = 0; i < Tiles; ++i) {
      const float next = fmaxf(m, maxima[i]);
      const float alpha = expf(m - next);
      m = next;
      if (!group) {
        sum = sum * alpha + totals[i];
        acc0 = acc0 * alpha + weighted0[i][lane];
        acc1 = acc1 * alpha + weighted1[i][lane];
      }
    }
  }
  if (!group) {
    out[offset + 2 * lane] = acc0 / sum;
    out[offset + 2 * lane + 1] = acc1 / sum;
  }
}

template<unsigned Splits = 16>
__global__ void GqaGlobalAttention128(const float* __restrict__ q,
                                      const KvGroup* __restrict__ k,
                                      const KvGroup* __restrict__ v,
                                      float* __restrict__ split_scratch,
                                      std::size_t start, float scale,
                                      const std::size_t* d_start = nullptr) {
  const unsigned row = blockIdx.x;
  const unsigned kv = blockIdx.y / Splits;
  const unsigned split = blockIdx.y % Splits;
  // Phase 13B-2: d_start reads the first position of a captured graph
  // round from the device; the launch-time start applies when it is null.
  const std::size_t s = d_start ? *d_start : start;
  const std::size_t position = s + row;
  const std::size_t total_tiles = (position + 64) / 64;
  const std::size_t t_begin = (total_tiles * split) / Splits;
  const std::size_t t_end = (total_tiles * (split + 1)) / Splits;
  const unsigned tid = threadIdx.x;
  const unsigned h = tid / 16;     // query head inside the KV head
  const unsigned lane = tid % 16;  // 16 lanes share one query head
  float* slot = split_scratch +
                ((std::size_t)row * 32 + kv * 16 + h) * Splits *
                    kGqaSplitWords +
                split * kGqaSplitWords;
  if (t_begin >= t_end) {
    // Empty split: publish the identity (m = -inf, sum = 0, acc = 0) for
    // all 16 heads so the merge weights it with expf(-inf) = 0.
    for (unsigned i = tid; i < 16 * kGqaSplitWords; i += 256) {
      const unsigned head = i / kGqaSplitWords;
      const unsigned word = i % kGqaSplitWords;
      split_scratch[((std::size_t)row * 32 + kv * 16 + head) * Splits *
                        kGqaSplitWords +
                    split * kGqaSplitWords + word] =
          word == 0 ? -INFINITY : 0.F;
    }
    return;
  }
  // 8 KB of queries, one 64x65 binary16 tile (K then V, 16.6 KB) and 4 KB
  // of probabilities: 28.9 KB of LDS in total.
  __shared__ float q_tile[16][128];
  __shared__ __half2 tile[64][kKeyStride];
  __shared__ float probs[16][64];
  for (unsigned i = tid; i < 16 * 128; i += 256)
    q_tile[i / 128][i % 128] =
        q[((std::size_t)row * 32 + kv * 16 + i / 128) * 128 + i % 128];
  // One thread unpacks one KvGroup (16 byte pairs); thread (key, group)
  // covers the tile's 64 keys x 4 groups per key, exactly the pairs
  // LoadPair would hand the reference kernel.
  const unsigned key = tid / 4;
  const unsigned group = tid % 4;
  float m = -INFINITY, sum = 0;
  float acc[8] = {0.F};
  __syncthreads();
  for (std::size_t tile_index = t_begin; tile_index < t_end; ++tile_index) {
    const std::size_t tile_pos = tile_index * 64;
    const std::size_t count =
        position + 1 - tile_pos < 64 ? position + 1 - tile_pos : 64;
    if (key < count) {
      const KvGroup& src = k[(tile_pos + key) * 8 + kv * 4 + group];
      const float d = __half2float(src.scale), z = __half2float(src.offset);
#pragma unroll
      for (unsigned p = 0; p < 16; ++p) {
        const unsigned byte = src.pairs[p];
        tile[key][group * 16 + p] =
            __floats2half2_rn(((byte & 15u) + z) * d, ((byte >> 4) + z) * d);
      }
    }
    __syncthreads();
    // Head group h, lane `lane`: four keys at lane, lane+16, lane+32 and
    // lane+48 against the shared query of head h.
    float s[4];
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
      const unsigned k_idx = lane + 16 * j;
      float dot = 0;
      if (k_idx < count) {
#pragma unroll 16
        for (unsigned p = 0; p < 64; ++p) {
          const float2 pair = __half22float2(tile[k_idx][p]);
          dot += q_tile[h][2 * p] * pair.x;
          dot += q_tile[h][2 * p + 1] * pair.y;
        }
        s[j] = dot * scale;
      } else {
        s[j] = -INFINITY;
      }
    }
    // A width-16 butterfly keeps the two head groups of a wave apart;
    // offsets 1..8 span all 16 lanes of one head.
    float tile_max = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3]));
#pragma unroll
    for (unsigned step = 1; step < 16; step <<= 1)
      tile_max = fmaxf(tile_max, __shfl_xor(tile_max, step, 16));
    const float m_new = fmaxf(m, tile_max);
    const float alpha = m == -INFINITY ? 0.F : expf(m - m_new);
    float tile_sum = 0;
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
      const unsigned k_idx = lane + 16 * j;
      const float p = k_idx < count ? expf(s[j] - m_new) : 0.F;
      probs[h][k_idx] = p;
      tile_sum += p;
    }
#pragma unroll
    for (unsigned step = 1; step < 16; step <<= 1)
      tile_sum += __shfl_xor(tile_sum, step, 16);
    sum = sum * alpha + tile_sum;
#pragma unroll
    for (unsigned j = 0; j < 8; ++j)
      acc[j] *= alpha;
    __syncthreads();
    // The same 256 threads now unpack V over the tile they just consumed.
    if (key < count) {
      const KvGroup& src = v[(tile_pos + key) * 8 + kv * 4 + group];
      const float d = __half2float(src.scale), z = __half2float(src.offset);
#pragma unroll
      for (unsigned p = 0; p < 16; ++p) {
        const unsigned byte = src.pairs[p];
        tile[key][group * 16 + p] =
            __floats2half2_rn(((byte & 15u) + z) * d, ((byte >> 4) + z) * d);
      }
    }
    __syncthreads();
    // Lane `lane` owns the eight dimensions lane*8 .. lane*8+7 (four
    // binary16 pairs) of every key of the tile, weighted by probs.
    const unsigned c_base = lane * 4;
    for (std::size_t i = 0; i < count; ++i) {
      const float w = probs[h][i];
#pragma unroll
      for (unsigned d = 0; d < 4; ++d) {
        const float2 pair = __half22float2(tile[i][c_base + d]);
        acc[2 * d] += w * pair.x;
        acc[2 * d + 1] += w * pair.y;
      }
    }
    m = m_new;
    __syncthreads();
  }
  // Publish the partial state: lane 0 and the lanes agree on (m, sum);
  // every lane writes its eight accumulators (dims lane*8 .. lane*8+7).
  slot[0] = m;
  slot[1] = sum;
#pragma unroll
  for (unsigned j = 0; j < 8; ++j)
    slot[2 + lane * 8 + j] = acc[j];
}

// Exact fold of the Splits partial softmaxes of one (row, head): one
// thread per output dimension, global max first, then the rescaled sums.
template<unsigned Splits = 16>
__global__ void MergeGlobalSplits(const float* __restrict__ split_scratch,
                                  float* __restrict__ out) {
  const unsigned d = threadIdx.x;  // one of the 128 output dimensions
  const float* base = split_scratch +
                      ((std::size_t)blockIdx.x * 32 + blockIdx.y) * Splits *
                          kGqaSplitWords;
  float maximum = -INFINITY;
  for (unsigned s = 0; s < Splits; ++s)
    maximum = fmaxf(maximum, base[s * kGqaSplitWords]);
  float total = 0, acc = 0;
  for (unsigned s = 0; s < Splits; ++s) {
    const float weight = expf(base[s * kGqaSplitWords] - maximum);
    total += base[s * kGqaSplitWords + 1] * weight;
    acc += base[s * kGqaSplitWords + 2 + d] * weight;
  }
  out[((std::size_t)blockIdx.x * 32 + blockIdx.y) * 128 + d] = acc / total;
}

// Phase 5, decode selection. The bound of a block is
//   scale * sum_d max(q[d] * k_min[d], q[d] * k_max[d]),
// an upper bound of every q.k dot the block holds (each product is at the
// same-sign extreme of its dimension's interval), so a block whose bound
// falls below the 32nd best can never hide the round's best dot. The
// sink blocks {0, 1} and the 16 tail blocks [num_blocks - 16,
// num_blocks - 1] are always kept; across the middle blocks [2,
// num_blocks - 17] each wave of 256 blocks bitonic-sorts its (bound, id)
// keys in LDS and merges them into a running top-32, which keeps the
// selection exact for any context. Output per (row, head): the count at
// sparse_scratch[(row * 32 + head) * 52], the <= 50 selected block ids in
// ascending order from word 1.
__device__ __forceinline__ std::uint64_t BoundKey(float bound,
                                                  unsigned block) {
  const std::uint32_t bits = __float_as_uint(bound);
  // Order-preserving map of binary32 onto uint32 (negatives flipped,
  // positives biased); the block id breaks ties.
  const std::uint32_t sorted =
      bits ^ (0x80000000U | (0U - static_cast<std::uint32_t>(bits >> 31)));
  return (static_cast<std::uint64_t>(sorted) << 32) | block;
}

// Bitonic sort of keys[0 .. n - 1] (n a power of two, n <= blockDim.x) in
// descending order; every thread of the workgroup must call it.
__device__ void BitonicSortDescending(std::uint64_t* keys, unsigned n,
                                      unsigned tid) {
  for (unsigned size = 2; size <= n; size <<= 1) {
    for (unsigned step = size >> 1; step > 0; step >>= 1) {
      const unsigned other = tid ^ step;
      if (other < n && other > tid) {
        const bool descending = !(tid & size);
        const std::uint64_t a = keys[tid], b = keys[other];
        if ((a < b) == descending) {
          keys[tid] = b;
          keys[other] = a;
        }
      }
      __syncthreads();
    }
  }
}

constexpr unsigned kSparseMiddleTopK = 128;
constexpr unsigned kSparseMaxBlocks = 18 + kSparseMiddleTopK;  // 146
constexpr unsigned kSparseStride = 152;  // count + <= 146 ids + pad

__global__ void SelectGlobalBlocks(const float* q, const __half* key_bounds,
                                   unsigned* sparse_scratch,
                                   std::size_t start, float scale) {
  constexpr unsigned kThreads = 256;
  __shared__ std::uint64_t wave[kThreads];
  __shared__ std::uint64_t running[kSparseMiddleTopK];
  __shared__ unsigned ids[256];
  const unsigned tid = threadIdx.x;
  const std::size_t row = blockIdx.x;
  const unsigned head = blockIdx.y;
  const std::size_t position = start + row;
  const unsigned num_blocks = static_cast<unsigned>(
      (position + gguf_plan::kGlobalBlockTokens) / gguf_plan::kGlobalBlockTokens);
  const unsigned kv = head / 16;  // 32 query heads over two KV heads
  const float* qrow = q + (row * 32 + head) * 128;
  const __half2* bounds =
      reinterpret_cast<const __half2*>(key_bounds) + kv * 128;
  const unsigned middle = num_blocks >= 19 ? num_blocks - 18 : 0;
  if (tid < kSparseMiddleTopK)
    running[tid] = 0;
  __syncthreads();
  for (unsigned base = 0; base < middle; base += kThreads) {
    std::uint64_t key = 0;
    const unsigned m = base + tid;
    if (m < middle) {
      const unsigned block = 2 + m;
      float bound = 0.F;
      for (unsigned i = 0; i < 64; ++i) {
        const float2 mn = __half22float2(bounds[std::size_t(block) * 256 + i]);
        const float2 mx =
            __half22float2(bounds[std::size_t(block) * 256 + 64 + i]);
        const float q0 = qrow[2 * i], q1 = qrow[2 * i + 1];
        bound += fmaxf(q0 * mn.x, q0 * mx.x) + fmaxf(q1 * mn.y, q1 * mx.y);
      }
      key = BoundKey(bound * scale, block);
    }
    wave[tid] = key;
    __syncthreads();
    BitonicSortDescending(wave, kThreads, tid);
    // Merge wave's top-128 and running top-128 (both sorted descending).
    std::uint64_t picked = 0;
    if (tid < kSparseMiddleTopK) {
      unsigned i = 0, j = 0;
      for (unsigned step = 0; step < tid; ++step) {
        if (j >= kSparseMiddleTopK ||
            (i < kSparseMiddleTopK && wave[i] >= running[j]))
          ++i;
        else
          ++j;
      }
      picked = i >= kSparseMiddleTopK
                   ? running[j]
                   : (j >= kSparseMiddleTopK
                          ? wave[i]
                          : (wave[i] >= running[j] ? wave[i] : running[j]));
    }
    __syncthreads();
    if (tid < kSparseMiddleTopK)
      running[tid] = picked;
    __syncthreads();
  }
  // Assemble the <= 146 candidates: sinks {0, 1}, the 16 tail blocks and
  // the top-128 middle blocks.
  if (tid < kSparseMaxBlocks) {
    unsigned id;
    if (tid < 2) {
      id = tid;
    } else if (tid < 18) {
      id = num_blocks - 16 + (tid - 2);
    } else {
      const std::uint64_t key = running[tid - 18];
      id = key ? static_cast<unsigned>(key & 0xFFFFFFFFu) : 0xFFFFFFFFu;
    }
    ids[tid] = id;
  } else {
    ids[tid] = 0xFFFFFFFFu;
  }
  __syncthreads();
  // Ascending bitonic sort of the 256 slots; sentinels end up last.
  for (unsigned size = 2; size <= 256; size <<= 1) {
    for (unsigned step = size >> 1; step > 0; step >>= 1) {
      const unsigned other = tid ^ step;
      if (other > tid) {
        const bool ascending = (tid & size) == 0;
        const bool swap = ascending ? ids[tid] > ids[other]
                                    : ids[tid] < ids[other];
        if (swap) {
          const unsigned held = ids[tid];
          ids[tid] = ids[other];
          ids[other] = held;
        }
      }
      __syncthreads();
    }
  }
  if (!tid) {
    unsigned count = 18;
    for (unsigned i = 18; i < kSparseMaxBlocks && ids[i] != 0xFFFFFFFFu; ++i)
      ++count;
    unsigned* dst = sparse_scratch + (row * 32 + head) * kSparseStride;
    dst[0] = count;
    for (unsigned i = 0; i < count; ++i)
      dst[1 + i] = ids[i];
  }
}

// Phase 5, decode attention: the block-sparse twin of
// ParallelGlobalAttention128<8> -- the same online softmax, tile reduction
// and fold, one selected 64-key block per tile group per round -- that
// iterates the <= 146 blocks SelectGlobalBlocks wrote in ascending order
// instead of every tile up to the query.
__global__ void SparseGlobalAttention128(
    const float* __restrict__ q, const KvGroup* __restrict__ k,
    const KvGroup* __restrict__ v, float* __restrict__ out,
    const unsigned* __restrict__ sparse_scratch, std::size_t start,
    float scale) {
  constexpr unsigned Tiles = 8;
  static_assert(kTile == 64 && Tiles >= 2);
  const unsigned lane = threadIdx.x % kTile;
  const unsigned group = threadIdx.x / kTile;
  const unsigned offset = (blockIdx.x * 32 + blockIdx.y) * 128;
  // Global layers: 2 KV heads, one linear slot stride of 128 half2s.
  const unsigned kv = blockIdx.y / 16;
  const std::size_t position = start + blockIdx.x;
  const unsigned* selected =
      sparse_scratch +
      (std::size_t(blockIdx.x) * 32 + blockIdx.y) * kSparseStride;
  const unsigned blocks = selected[0];
  __shared__ float query[128], scores[Tiles][kTile], probs[Tiles][kTile];
  __shared__ float maxima[Tiles], totals[Tiles];
  __shared__ float weighted0[Tiles][kTile], weighted1[Tiles][kTile];
  if (threadIdx.x < 128)
    query[threadIdx.x] = q[offset + threadIdx.x];
  float m = -INFINITY, sum = 0, acc0 = 0, acc1 = 0;
  __syncthreads();
  for (unsigned base = 0; base < blocks; base += Tiles) {
    const unsigned pick = base + group;
    const std::size_t tile =
        pick < blocks ? std::size_t(selected[1 + pick]) * kTile : 0;
    const std::size_t count =
        pick < blocks && tile <= position
            ? (position + 1 - tile < kTile ? position + 1 - tile : kTile)
            : 0;
    float score = -INFINITY;
    if (lane < count) {
      float dot = 0;
#pragma unroll 16
      for (unsigned d = 0; d < 64; ++d) {
        const auto pair =
            __half22float2(LoadPair(k, (tile + lane) * 128 + kv * 64 + d));
        dot += query[2 * d] * pair.x;
        dot += query[2 * d + 1] * pair.y;
      }
      score = dot * scale;
    }
    scores[group][lane] = score;
    __syncthreads();
    const float high = ReduceTile<true>(scores[group], lane % 32);
    if (!lane)
      maxima[group] = high;
    __syncthreads();
    float through = m;
#pragma unroll
    for (unsigned i = 0; i < Tiles; ++i)
      if (i <= group)
        through = fmaxf(through, maxima[i]);
    probs[group][lane] = lane < count ? expf(score - through) : 0.F;
    __syncthreads();
    const float mass = ReduceTile<false>(probs[group], lane % 32);
    if (!lane)
      totals[group] = mass;
    float x = 0, y = 0;
#pragma unroll 16
    for (unsigned i = 0; i < count; ++i) {
      const auto pair =
          __half22float2(LoadPair(v, (tile + i) * 128 + kv * 64 + lane));
      x += probs[group][i] * pair.x;
      y += probs[group][i] * pair.y;
    }
    weighted0[group][lane] = x;
    weighted1[group][lane] = y;
    __syncthreads();
    // Inactive groups past the selection have maximum -inf and zero mass.
    // The next scores barrier protects these arrays until the fold is
    // complete.
#pragma unroll
    for (unsigned i = 0; i < Tiles; ++i) {
      const float next = fmaxf(m, maxima[i]);
      const float alpha = expf(m - next);
      m = next;
      if (!group) {
        sum = sum * alpha + totals[i];
        acc0 = acc0 * alpha + weighted0[i][lane];
        acc1 = acc1 * alpha + weighted1[i][lane];
      }
    }
  }
  if (!group) {
    out[offset + 2 * lane] = acc0 / sum;
    out[offset + 2 * lane + 1] = acc1 / sum;
  }
}

// Diagnostic only (gguf_ops.hpp, AttentionLlamaCpuF16): llama.cpp's CPU
// flash attention with a binary16 cache, as in ggml-cpu ops.cpp
// ggml_compute_forward_flash_attn_ext_f16_one_chunk: q rounded to binary16,
// one key at a time in order, running max M and sum S in FP32, the value
// accumulator VKQ16 kept in binary16 (rounded after every scale and every
// multiply-add), out = VKQ16 * (1 / S). One work-group per (row, query
// head), blockDim.x == dim, a fixed tree for the q.k dot.
__global__ void AttentionLlamaCpuF16Kernel(
    const float* q, const __half* k_cache, const __half* v_cache, float* out,
    std::size_t start, std::size_t q_heads, std::size_t kv_heads,
    std::size_t dim, std::size_t window, float scale,
    std::size_t kv_capacity) {
  __shared__ float reduce[256];
  const std::size_t r = blockIdx.x;
  const std::size_t h = blockIdx.y;
  const std::size_t t = threadIdx.x;
  const std::size_t position = start + r;
  const std::size_t kv = h / (q_heads / kv_heads);
  const std::size_t width = kv_heads * dim;
  const std::size_t first = gguf_plan::FirstKey(position, window);
  const float qv =
      __half2float(__float2half_rn(q[(r * q_heads + h) * dim + t]));
  float m = -INFINITY;
  float s_sum = 0.0F;
  __half acc = __float2half_rn(0.0F);
  for (std::size_t key = first; key <= position; ++key) {
    const std::size_t slot = kv_capacity ? key % kv_capacity : key;
    reduce[t] = qv * __half2float(k_cache[slot * width + kv * dim + t]);
    __syncthreads();
    for (std::size_t half = blockDim.x / 2; half > 0; half >>= 1) {
      if (t < half)
        reduce[t] = reduce[t] + reduce[t + half];
      __syncthreads();
    }
    const float s = reduce[0] * scale;
    __syncthreads();
    const float m_old = m;
    float ms = 1.0F;
    float vs = 1.0F;
    if (s > m) {
      m = s;
      ms = expf(m_old - m);
      acc = __float2half_rn(__half2float(acc) * ms);
    } else {
      vs = expf(s - m);
    }
    const float value = __half2float(v_cache[slot * width + kv * dim + t]);
    acc = __float2half_rn(__half2float(acc) + value * vs);
    s_sum = s_sum * ms + vs;
  }
  out[(r * q_heads + h) * dim + t] = __half2float(acc) * (1.0F / s_sum);
}

__device__ std::size_t PointIndex() {
  return (static_cast<std::size_t>(blockIdx.y) * gridDim.x + blockIdx.x) *
             blockDim.x +
         threadIdx.x;
}

__global__ void SigmoidMulKernel(float* values, const float* gate,
                                 std::size_t count) {
  const auto i = PointIndex();
  if (i < count)
    values[i] = values[i] * (1.0F / (1.0F + expf(-gate[i])));
}

__global__ void SwiGluKernel(float* gate, const float* up, std::size_t count) {
  const auto i = PointIndex();
  if (i < count) {
    const float x = gate[i];
    gate[i] = (x / (1.0F + expf(-x))) * up[i];
  }
}

__global__ void AddKernel(float* inout, const float* other, std::size_t count) {
  const auto i = PointIndex();
  if (i < count)
    inout[i] = inout[i] + other[i];
}

__device__ float ApplySoftcap(float value, float scale, float cap,
                              float inverse_cap) {
  float z = value * scale;
  if (cap != 0.0F) {
    z = z * inverse_cap;
    z = tanhf(z);
    z = z * cap;
  }
  return z;
}

__global__ void SoftcapKernel(float* values, std::size_t count, float scale,
                              float cap, float inverse_cap) {
  const auto i = PointIndex();
  if (i >= count)
    return;
  values[i] = ApplySoftcap(values[i], scale, cap, inverse_cap);
}

__global__ void SoftmaxRowsKernel(float* values, std::size_t width) {
  __shared__ float scratch[kRowThreads];
  __shared__ double sums[kRowThreads];
  float* x = values + blockIdx.x * width;
  const unsigned t = threadIdx.x;
  float best = -INFINITY;
  for (std::size_t i = t; i < width; i += blockDim.x)
    best = fmaxf(best, x[i]);
  scratch[t] = best;
  __syncthreads();
  for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
    if (t < s)
      scratch[t] = fmaxf(scratch[t], scratch[t + s]);
    __syncthreads();
  }
  const float maximum = scratch[0];
  double sum = 0.0;
  for (std::size_t i = t; i < width; i += blockDim.x) {
    const float e = expf(x[i] - maximum);
    x[i] = e;
    sum += static_cast<double>(e);
  }
  const double total = BlockSumDouble(sum, sums);
  const float inverse = static_cast<float>(1.0 / total);
  for (std::size_t i = t; i < width; i += blockDim.x)
    x[i] = x[i] * inverse;
}

struct LogitWinner {
  float score;
  int id;
};

constexpr int kNoWinnerId = std::numeric_limits<int>::max();

__device__ LogitWinner BetterLogit(LogitWinner a, LogitWinner b) {
  return (b.score > a.score || (b.score == a.score && b.id < a.id)) ? b : a;
}

__device__ LogitWinner WaveLogitWinner(LogitWinner x) {
#pragma unroll
  for (int step = 16; step; step /= 2)
    x = BetterLogit(
        x, {__shfl_xor(x.score, step, 32), __shfl_xor(x.id, step, 32)});
  return x;
}

__device__ LogitWinner BlockLogitWinner(LogitWinner x) {
  __shared__ LogitWinner shared[8];
  const unsigned t = threadIdx.x;
  x = WaveLogitWinner(x);
  if (!(t % 32))
    shared[t / 32] = x;
  __syncthreads();
  // Repeat the eight wave winners to fill a wave. Only lane zero writes.
  return WaveLogitWinner(shared[t % 8]);
}

// Reduce disjoint vocabulary tiles, then their winners. Resolve ties
// on the final rounded softcap values.
constexpr unsigned kArgmaxItems = 16;
static_assert(kRowThreads == 256);

__global__ void SplitArgmax(const float* values, unsigned width,
                            unsigned stride, float scale, float cap,
                            float inverse, LogitWinner* temp) {
  const float* row = values + blockIdx.y * stride;
  const unsigned tile = blockIdx.x * kRowThreads * kArgmaxItems + threadIdx.x;
  LogitWinner best{-INFINITY, kNoWinnerId};
#pragma unroll
  for (unsigned j = 0; j < kArgmaxItems; ++j) {
    const unsigned i = tile + kRowThreads * j;
    if (i < width) {
      float z = ApplySoftcap(row[i], scale, cap, inverse);
      // NaN at zero must win and can be represented as +infinity
      // since no earlier id can tie it.
      if (!i && isnan(z))
        z = INFINITY;
      best = BetterLogit(best, {z, static_cast<int>(i)});
    }
  }
  best = BlockLogitWinner(best);
  if (!threadIdx.x)
    temp[blockIdx.y * gridDim.x + blockIdx.x] = best;
}

__global__ void MergeArgmax(const LogitWinner* temp, unsigned count, int* ids) {
  LogitWinner best{-INFINITY, kNoWinnerId};
  for (unsigned i = threadIdx.x; i < count; i += kRowThreads)
    best = BetterLogit(best, temp[blockIdx.x * count + i]);
  best = BlockLogitWinner(best);
  if (!threadIdx.x)
    ids[blockIdx.x] = best.id;
}

__global__ void ArgmaxRowsKernel(const float* values, std::size_t stride,
                                 std::size_t width, std::int32_t* out) {
  __shared__ float best_value[kRowThreads];
  __shared__ std::int32_t best_index[kRowThreads];
  const float* x = values + blockIdx.x * stride;
  const unsigned t = threadIdx.x;
  float value = -INFINITY;
  std::int32_t index = -1;
  for (std::size_t i = t; i < width; i += blockDim.x) {
    // Match the host's strict comparison even if a logit is NaN. A NaN
    // at index zero stays the winner; later NaNs never replace a value.
    if (i == 0 || x[i] > value || (index < 0 && x[i] == value)) {
      value = x[i];
      index = static_cast<std::int32_t>(i);
    }
  }
  best_value[t] = value;
  best_index[t] = index;
  __syncthreads();
  for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
    if (t < s) {
      const float other = best_value[t + s];
      const std::int32_t other_index = best_index[t + s];
      if (other_index >= 0 &&
          (best_index[t] < 0 || other > best_value[t] ||
           (other == best_value[t] && other_index < best_index[t]))) {
        best_value[t] = other;
        best_index[t] = other_index;
      }
    }
    __syncthreads();
  }
  if (t == 0)
    out[blockIdx.x] = best_index[0];
}

// Diagnostic only (see gguf_ops.hpp, Q8KRoundTrip): one work-group per
// (256-value block, row), one value per thread. ggml quantize_row_q8_K_ref:
// the value of largest magnitude (first on ties) gives iscale = -127 / max,
// q = nearest (half to even) of iscale * x capped at 127, d = 1 / iscale.
__global__ void Q8KRoundTripKernel(const float* in, float* out,
                                   std::size_t width) {
  __shared__ float best_abs[256];
  __shared__ float best_value[256];
  __shared__ unsigned best_at[256];
  const unsigned t = threadIdx.x;
  const std::size_t at = blockIdx.y * width + blockIdx.x * 256 + t;
  const float x = in[at];
  best_abs[t] = fabsf(x);
  best_value[t] = x;
  best_at[t] = t;
  __syncthreads();
  for (unsigned s = 128; s > 0; s >>= 1) {
    if (t < s) {
      const float other = best_abs[t + s];
      if (other > best_abs[t] ||
          (other == best_abs[t] && best_at[t + s] < best_at[t])) {
        best_abs[t] = other;
        best_value[t] = best_value[t + s];
        best_at[t] = best_at[t + s];
      }
    }
    __syncthreads();
  }
  if (best_abs[0] == 0.F) {
    out[at] = 0.F;
    return;
  }
  const float iscale = -127.F / best_value[0];
  const int q = min(127, static_cast<int>(rintf(iscale * x)));
  out[at] = (1.F / iscale) * static_cast<float>(q);
}

dim3 PointGrid(std::size_t count) {
  const auto grid = native::PointwiseLaunchGrid(count, kPointThreads);
  return dim3(grid.x, grid.y);
}

}  // namespace

void EmbedRows(QuantType type, const void* table, std::size_t row_bytes,
               const std::uint32_t* ids, float* out, std::size_t rows,
               std::size_t width, float eps, hipStream_t stream) {
  if (!rows)
    return;
  if (width % 16)
    throw std::invalid_argument("Muse-Glimmer GGUF: embedding width % 16");
  EmbedRowsKernel<<<rows, kRowThreads, 0, stream>>>(
      type, static_cast<const char*>(table), row_bytes, ids, out, width, eps);
  CheckLaunch("embedding");
}

void GatherRows(QuantType type, const void* table, std::size_t row_bytes,
                const std::uint32_t* ids, float* out, std::size_t rows,
                std::size_t width, hipStream_t stream) {
  if (!rows)
    return;
  if (width % 16)
    throw std::invalid_argument("Muse-Glimmer GGUF: embedding width % 16");
  GatherRowsKernel<<<rows, kRowThreads, 0, stream>>>(
      type, static_cast<const char*>(table), row_bytes, ids, out, width);
  CheckLaunch("gather rows");
}

// Phase 13B-1: shared validation of the two gather entry points below.
void ValidateDraftGather(const GgufDeviceTensor& table, std::uint32_t mask,
                         float* out, std::size_t rows) {
  if (!table.data || !out || !rows || rows > gguf_plan::kGroupRows ||
      !table.cols || table.cols % 16 || !IsBlockType(table.type) ||
      table.layout != GgufLayout::kCanonical || mask >= table.rows ||
      table.row_bytes != RowBytes(table.type, table.cols))
    throw std::invalid_argument("DFlash: invalid embedding gather");
}

void GatherDraftRows(const GgufDeviceTensor& table, std::uint32_t anchor,
                     std::uint32_t mask, float* out, std::size_t rows,
                     hipStream_t stream) {
  ValidateDraftGather(table, mask, out, rows);
  if (anchor >= table.rows)
    throw std::invalid_argument("DFlash: invalid embedding gather");
  GatherRowsKernel<<<rows, kRowThreads, 0, stream>>>(
      table.type, static_cast<const char*>(table.data), table.row_bytes,
      DraftIds{anchor, mask}, out, table.cols);
  CheckLaunch("gather draft block");
}

// Phase 13B-1: the same gather, but the anchor is read from `d_anchor`
// (a device uint32) at run time. A graph captured with this overload
// stays valid as the anchor of the round advances: only the 16-byte
// scalar buffer is rewritten between rounds.
void GatherDraftRowsFromPtr(const GgufDeviceTensor& table,
                            const std::uint32_t* d_anchor, std::uint32_t mask,
                            float* out, std::size_t rows,
                            hipStream_t stream) {
  ValidateDraftGather(table, mask, out, rows);
  if (!d_anchor)
    throw std::invalid_argument("DFlash: device anchor required");
  GatherRowsKernel<<<rows, kRowThreads, 0, stream>>>(
      table.type, static_cast<const char*>(table.data), table.row_bytes,
      DraftIdsPtr{d_anchor, mask}, out, table.cols);
  CheckLaunch("gather draft block from device anchor");
}

void DequantizeRows(QuantType type, const void* matrix, std::size_t row_bytes,
                    std::size_t first, std::size_t rows, std::size_t width,
                    float* out, hipStream_t stream) {
  if (!rows)
    return;
  if (width % 16)
    throw std::invalid_argument("Muse-Glimmer GGUF: row width % 16");
  DequantizeRowsKernel<<<rows, kRowThreads, 0, stream>>>(
      type, static_cast<const char*>(matrix), row_bytes, first, out, width);
  CheckLaunch("dequantize");
}

void RmsNorm(const float* in, const float* weight, float* out, std::size_t rows,
             std::size_t width, float eps, hipStream_t stream) {
  if (!rows)
    return;
  RmsNormKernel<false><<<rows, kRowThreads, 0, stream>>>(in, weight, out, width,
                                                         eps, nullptr, 0);
  CheckLaunch("rms norm");
}

void PostNormAdd(const float* branch, const float* weight, float* residual,
                 std::size_t rows, std::size_t width, float eps,
                 hipStream_t stream, float* tap, std::size_t tap_stride) {
  if (!rows)
    return;
  if (tap)
    RmsNormKernel<true, true><<<rows, kRowThreads, 0, stream>>>(
        branch, weight, residual, width, eps, tap, tap_stride);
  else
    RmsNormKernel<true><<<rows, kRowThreads, 0, stream>>>(
        branch, weight, residual, width, eps, nullptr, 0);
  CheckLaunch("post norm and residual");
}

void PostNormAddRmsNorm(const float* branch, const float* weight,
                        float* residual, const float* next_weight,
                        float* normed, std::size_t rows, std::size_t width,
                        float post_eps, float next_eps, hipStream_t stream,
                        float* tap, std::size_t tap_stride) {
  if (!rows)
    return;
  if (tap)
    PostNormAddRmsNormKernel<true><<<rows, kRowThreads, 0, stream>>>(
        branch, weight, residual, next_weight, normed, width, post_eps,
        next_eps, tap, tap_stride);
  else
    PostNormAddRmsNormKernel<false><<<rows, kRowThreads, 0, stream>>>(
        branch, weight, residual, next_weight, normed, width, post_eps,
        next_eps, nullptr, 0);
  CheckLaunch("post norm add and rms norm");
}

void ResidualAddRmsNorm(float* residual, const float* delta,
                        const float* norm_weight, float* normed,
                        std::size_t rows, std::size_t width, float eps,
                        hipStream_t stream) {
  if (!rows)
    return;
  ResidualAddRmsNormKernel<<<rows, kRowThreads, 0, stream>>>
      (residual, delta, norm_weight, normed, width, eps);
  CheckLaunch("residual add and rms norm");
}

void HeadRmsNorm(float* values, const float* weight, std::size_t rows,
                 std::size_t heads, std::size_t dim, std::size_t row_stride,
                 float eps, hipStream_t stream) {
  if (!rows)
    return;
  HeadRmsNormKernel<<<dim3(rows, heads), kHeadThreads, 0, stream>>>(
      values, weight, heads, dim, row_stride, eps);
  CheckLaunch("head norm");
}

void RopeNorm(float* q, float* k, std::size_t rows, std::size_t q_heads,
              std::size_t k_heads, std::size_t dim, std::size_t start,
              const float* cosines, const float* sines, hipStream_t stream) {
  if (!rows)
    return;
  RopeNormKernel<<<dim3(rows, q_heads), 64, 0, stream>>>(q, q_heads, dim, start,
                                                         cosines, sines);
  RopeNormKernel<<<dim3(rows, k_heads), 64, 0, stream>>>(k, k_heads, dim, start,
                                                         cosines, sines);
  CheckLaunch("rope");
}

void PrepareHeads128(float* q, const float* k, const float* v,
                     const float* q_weight, const float* k_weight,
                     void* k_cache, void* v_cache, std::size_t rows,
                     std::size_t start, float eps, const float* cosines,
                     const float* sines, hipStream_t stream, bool tiled_keys,
                     std::size_t kv_capacity) {
  if (!rows)
    return;
  const dim3 grid(rows, 34);
  auto* kc = static_cast<__half*>(k_cache);
  auto* vc = static_cast<__half*>(v_cache);
  if (cosines)
    PrepareHeads128Kernel<true>
        <<<grid, 32, 0, stream>>>(q, k, v, q_weight, k_weight, kc, vc, start,
                                  eps, cosines, sines, tiled_keys,
                                  kv_capacity);
  else
    PrepareHeads128Kernel<false>
        <<<grid, 32, 0, stream>>>(q, k, v, q_weight, k_weight, kc, vc, start,
                                  eps, nullptr, nullptr, tiled_keys,
                                  kv_capacity);
  CheckLaunch("target head norms, rotation and cache write");
}

// Phase 13B-2: the same prepare with the first position of the round read
// from `d_start` (a device size_t) inside the kernel, so one captured HIP
// graph serves every steady-state append round without node updates.
void PrepareHeads128FromPtr(float* q, const float* k, const float* v,
                            const float* q_weight, const float* k_weight,
                            __half* k_cache, __half* v_cache,
                            std::size_t rows, const std::size_t* d_start,
                            float eps, const float* cosines,
                            const float* sines, hipStream_t stream,
                            bool tiled_keys, std::size_t kv_capacity) {
  if (!rows)
    return;
  if (!d_start)
    throw std::invalid_argument("Muse-Glimmer device start required");
  const dim3 grid(rows, 34);
  if (cosines)
    PrepareHeads128Kernel<true>
        <<<grid, 32, 0, stream>>>(q, k, v, q_weight, k_weight, k_cache, v_cache,
                                  0, eps, cosines, sines, tiled_keys,
                                  kv_capacity, d_start);
  else
    PrepareHeads128Kernel<false>
        <<<grid, 32, 0, stream>>>(q, k, v, q_weight, k_weight, k_cache, v_cache,
                                  0, eps, nullptr, nullptr, tiled_keys,
                                  kv_capacity, d_start);
  CheckLaunch("target head norms from device start");
}

void WriteKv(const float* k, const float* v, void* k_cache, void* v_cache,
             std::size_t rows, std::size_t width, std::size_t start, bool fp32,
             hipStream_t stream, bool tiled_keys, std::size_t kv_capacity) {
  const auto count = rows * width;
  if (!count)
    return;
  if (tiled_keys && (fp32 || (width != 256 && width != 1024)))
    throw std::invalid_argument("Muse-Glimmer unsupported tiled key cache");
  WriteKvKernel<<<PointGrid(count), kPointThreads, 0, stream>>>(
      k, v, k_cache, v_cache, count, start * width, nullptr, fp32,
      tiled_keys ? static_cast<unsigned>(width) : 0U, width, kv_capacity);
  CheckLaunch("write kv");
}

// Phase 13B-1: the same write, but the first position is read from
// `d_start` (a device size_t) inside the kernel, so one captured graph
// serves every round of the draft.
void WriteKvFromPtr(const float* k, const float* v, void* k_cache,
                    void* v_cache, std::size_t rows, std::size_t width,
                    const std::size_t* d_start, bool fp32, hipStream_t stream,
                    bool tiled_keys, std::size_t kv_capacity) {
  const auto count = rows * width;
  if (!count)
    return;
  if (!d_start)
    throw std::invalid_argument("Muse-Glimmer device start required");
  if (tiled_keys && (fp32 || (width != 256 && width != 1024)))
    throw std::invalid_argument("Muse-Glimmer unsupported tiled key cache");
  WriteKvKernel<<<PointGrid(count), kPointThreads, 0, stream>>>(
      k, v, k_cache, v_cache, count, 0, d_start, fp32,
      tiled_keys ? static_cast<unsigned>(width) : 0U, width, kv_capacity);
  CheckLaunch("write kv from device start");
}

void WriteGlobalKv(const float* k, const float* v, void* keys, void* values,
                   std::size_t rows, std::size_t start, hipStream_t stream,
                   void* key_bounds, std::size_t total_positions) {
  if (!rows)
    return;
  PackGlobalKv<<<dim3(rows, 2), 256, 0, stream>>>(
      k, v, static_cast<KvGroup*>(keys), static_cast<KvGroup*>(values), start);
  CheckLaunch("pack global Q4 KV");
  if (key_bounds) {
    // Phase 5: refresh the exact bounds of every block the rows touch,
    // unpacked from the packed cache itself (see UpdateGlobalKeyBounds).
    const std::size_t total =
        total_positions ? total_positions : start + rows;
    const unsigned first_block = static_cast<unsigned>(
        start / gguf_plan::kGlobalBlockTokens);
    const unsigned last_block = static_cast<unsigned>(
        (total - 1) / gguf_plan::kGlobalBlockTokens);
    UpdateGlobalKeyBounds<<<dim3(last_block - first_block + 1, 2), 128, 0,
                            stream>>>(static_cast<const KvGroup*>(keys),
                                      static_cast<__half*>(key_bounds),
                                      first_block, total);
    CheckLaunch("update global key bounds");
  }
}

// Phase 13B-2: the same pack with the first position read from `d_start`
// (a device size_t) inside the kernels. The bounds refresh launches the
// fixed dim3(2, 2) grid: rows <= 16 spans at most two consecutive
// kGlobalBlockTokens blocks, and the kernel drops the beyond-block items.
void WriteGlobalKvFromPtr(const float* k, const float* v, void* keys,
                          void* values, std::size_t rows,
                          const std::size_t* d_start, hipStream_t stream,
                          void* key_bounds) {
  if (!rows)
    return;
  if (!d_start)
    throw std::invalid_argument("Muse-Glimmer device start required");
  PackGlobalKv<<<dim3(rows, 2), 256, 0, stream>>>(
      k, v, static_cast<KvGroup*>(keys), static_cast<KvGroup*>(values), 0,
      d_start);
  CheckLaunch("pack global Q4 KV from device start");
  if (key_bounds) {
    UpdateGlobalKeyBoundsFromPtr<<<dim3(2, 2), 128, 0, stream>>>(
        static_cast<const KvGroup*>(keys), static_cast<__half*>(key_bounds),
        rows, d_start);
    CheckLaunch("update global key bounds from device start");
  }
}

void GlobalKvAttention(const float* q, const void* keys, const void* values,
                       float* out, std::size_t rows, std::size_t start,
                       float scale, hipStream_t stream, void* key_bounds,
                       unsigned* sparse_scratch, void* split_scratch) {
  if (!rows)
    return;
  // Global layers keep the linear whole-context layout (kv_capacity 0).
  const auto* k = static_cast<const KvGroup*>(keys);
  const auto* v = static_cast<const KvGroup*>(values);
  // Phase 5 block-sparse global attention remains opt-in until further NIAH
  // verification; keep off by default (check.sh forbids env lookups in src/).
  constexpr bool allow_sparse = false;
  if (allow_sparse && rows <= 5 && start >= 4096 && key_bounds &&
      sparse_scratch) {
    // Phase 5: exact-upper-bound block-sparse decode. SelectGlobalBlocks
    // keeps the sink and the 16 tail blocks plus the top-32 middle blocks
    // by the exact per-block interval bound; SparseGlobalAttention128
    // attends those <= 50 blocks with the parallel kernel's arithmetic.
    const dim3 grid(static_cast<unsigned>(rows), 32);
    SelectGlobalBlocks<<<grid, 256, 0, stream>>>(
        q, static_cast<const __half*>(key_bounds), sparse_scratch, start,
        scale);
    CheckLaunch("select global sparse blocks");
    SparseGlobalAttention128<<<grid, 8 * kTile, 0, stream>>>(
        q, k, v, out, sparse_scratch, start, scale);
    CheckLaunch("sparse global Q4 KV attention");
    return;
  }
  if (!allow_sparse && rows <= 5 && start >= 2048 && split_scratch) {
    // Phase 6: exact 16:1 GQA split-K decode. One workgroup per (row, KV
    // head, split of 16) shares every unpacked 64-key tile across the 16
    // query heads (16x less global KV DRAM traffic, zero approximation);
    // MergeGlobalSplits folds the per-split (m, sum, acc) partials.
    constexpr unsigned kSplits = 16;
    GqaGlobalAttention128<kSplits>
        <<<dim3(static_cast<unsigned>(rows), 2 * kSplits), 256, 0, stream>>>(
            q, k, v, static_cast<float*>(split_scratch), start, scale);
    CheckLaunch("GQA split-K global attention");
    MergeGlobalSplits<kSplits>
        <<<dim3(static_cast<unsigned>(rows), 32), 128, 0, stream>>>(
            static_cast<const float*>(split_scratch), out);
    CheckLaunch("merge global Q4 KV splits");
    return;
  }
  if (start >= 255 && rows <= 5) {
    // Long-context decode: split each round of 64-key tiles across waves
    // exactly like TiledAttention128, bit-exact with the per-row kernel.
    const dim3 grid(static_cast<unsigned>(rows), 32);
    if (rows <= 2)
      ParallelGlobalAttention128<8><<<grid, 8 * kTile, 0, stream>>>(
          q, k, v, out, start, 0, scale, 0, 0);
    else
      ParallelGlobalAttention128<4><<<grid, 4 * kTile, 0, stream>>>(
          q, k, v, out, start, 0, scale, 0, 0);
  } else if (rows >= 6 && rows <= 16 && start >= 255 && split_scratch) {
    // Phase 15A: split-K verification flash for the multi-token rounds:
    // the 32-key tile loop of FastGlobalFlashPrefill128 splits over
    // kBestGlobalSplits ranges (4 * kBestGlobalSplits workgroups instead
    // of 4) and MergeGlobalSplits folds the partials exactly.
    constexpr unsigned kSplits = kBestGlobalSplits;
    FastGlobalFlashPrefillSplitK<kSplits>
        <<<dim3(static_cast<unsigned>((rows + 15) / 16), 4, kSplits), 256, 0,
           stream>>>(q, k, v, rows, start, 0, scale, 0, nullptr,
                     static_cast<float*>(split_scratch));
    CheckLaunch("split-K global flash prefill");
    MergeGlobalSplits<kSplits>
        <<<dim3(static_cast<unsigned>(rows), 32), 128, 0, stream>>>(
            static_cast<const float*>(split_scratch), out);
    CheckLaunch("merge global flash splits");
  } else if (rows >= 16 || (rows >= 6 && start >= 255)) {
    // Phase 10A/11: full 16-row blocks and multi-token verification batches
    // (rows 6..15, eliminating the single-wave Attention128Kernel cliff)
    // take FastGlobalFlashPrefill128 -- eight waves over one KV head halve
    // Q4 KV traffic and one KvGroup decode per thread replaces LoadPair.
    FastGlobalFlashPrefill128
        <<<dim3(static_cast<unsigned>((rows + 15) / 16), 4), 256, 0,
           stream>>>(q, k, v, out, rows, start, 0, scale, 0);
  } else {
    constexpr auto bytes = kTile * kKeyStride * sizeof(__half2);
    Attention128Kernel<false><<<dim3(static_cast<unsigned>(rows), 32), kTile,
                                bytes, stream>>>(q, k, v, out, start, 0, scale,
                                                 0, 0);
  }
  CheckLaunch("global Q4 KV attention");
}

// Phase 13B-2: the same global attention with the first position read from
// `d_start` (a device size_t) inside the kernel. One captured graph serves
// every start >= 255: rows <= 5 run the exact 16:1 GQA split-K when
// `split_scratch` is set (no start >= 2048 branch inside the graph), else
// the parallel kernel; rows 6..16 run FastGlobalFlashPrefillSplitK when
// `split_scratch` is set (Phase 15A), else FastGlobalFlashPrefill128. The
// empty splits of GqaGlobalAttention128 and FastGlobalFlashPrefillSplitK
// publish the identity state for any s.
void GlobalKvAttentionFromPtr(const float* q, const void* keys,
                              const void* values, float* out, std::size_t rows,
                              const std::size_t* d_start, float scale,
                              hipStream_t stream, void* split_scratch) {
  if (!rows)
    return;
  if (!d_start)
    throw std::invalid_argument("Muse-Glimmer device start required");
  // Global layers keep the linear whole-context layout (kv_capacity 0).
  const auto* k = static_cast<const KvGroup*>(keys);
  const auto* v = static_cast<const KvGroup*>(values);
  if (rows <= 5) {
    if (split_scratch) {
      // Exact lossless 16:1 GQA split-K decode at every start >= 255.
      constexpr unsigned kSplits = 16;
      GqaGlobalAttention128<kSplits>
          <<<dim3(static_cast<unsigned>(rows), 2 * kSplits), 256, 0, stream>>>(
              q, k, v, static_cast<float*>(split_scratch), 0, scale, d_start);
      CheckLaunch("GQA split-K global attention from device start");
      MergeGlobalSplits<kSplits>
          <<<dim3(static_cast<unsigned>(rows), 32), 128, 0, stream>>>(
              static_cast<const float*>(split_scratch), out);
      CheckLaunch("merge global Q4 KV splits from device start");
      return;
    }
    const dim3 grid(static_cast<unsigned>(rows), 32);
    if (rows <= 2)
      ParallelGlobalAttention128<8><<<grid, 8 * kTile, 0, stream>>>(
          q, k, v, out, 0, 0, scale, 0, 0, d_start);
    else
      ParallelGlobalAttention128<4><<<grid, 4 * kTile, 0, stream>>>(
          q, k, v, out, 0, 0, scale, 0, 0, d_start);
    CheckLaunch("parallel global Q4 KV attention from device start");
    return;
  }
  if (rows <= 16) {
    if (rows >= 6 && split_scratch) {
      // Phase 15A: split-K verification flash; a captured graph only
      // exists for rounds of at least 255 tokens, so the device start is
      // always >= 255 on this route.
      constexpr unsigned kSplits = kBestGlobalSplits;
      FastGlobalFlashPrefillSplitK<kSplits>
          <<<dim3(static_cast<unsigned>((rows + 15) / 16), 4, kSplits), 256,
             0, stream>>>(q, k, v, rows, 0, 0, scale, 0, d_start,
                          static_cast<float*>(split_scratch));
      CheckLaunch("split-K global flash prefill from device start");
      MergeGlobalSplits<kSplits>
          <<<dim3(static_cast<unsigned>(rows), 32), 128, 0, stream>>>(
              static_cast<const float*>(split_scratch), out);
      CheckLaunch("merge global flash splits from device start");
      return;
    }
    FastGlobalFlashPrefill128
        <<<dim3(static_cast<unsigned>((rows + 15) / 16), 4), 256, 0,
           stream>>>(q, k, v, out, rows, 0, 0, scale, 0, d_start);
    CheckLaunch("fast global flash prefill from device start");
    return;
  }
  throw std::invalid_argument(
      "Muse-Glimmer global attention from device start beyond 16 rows");
}

void TiledAttention128(const float* q, const void* keys, const void* values,
                       float* out, std::size_t rows, std::size_t start,
                       std::size_t window, float scale, hipStream_t stream,
                       std::optional<std::size_t> block_end,
                       std::size_t kv_capacity, void* split_scratch) {
  if (!rows)
    return;
  const dim3 grid(static_cast<unsigned>(rows), 32);
  const auto* k = static_cast<const __half2*>(keys);
  const auto* v = static_cast<const __half2*>(values);
  const bool parallel = rows <= 5 && start >= 255 && (!window || window >= 256);
  const bool draft_parallel =
      rows >= 2 && rows <= 16 && start >= 255 && (!window || window >= 256);
  if (block_end) {
    if (rows >= 6 && rows <= 16 && split_scratch &&
        (!window || window >= 256)) {
      // Phase 15C: draft split-K flash -- the proposal block's 64-key
      // tile loop splits over kBestDraftSplits ranges (8 KV heads x
      // kBestDraftSplits workgroups instead of one workgroup per row),
      // so the window cache travels once per KV head instead of once per
      // draft row, and MergeGlobalSplits folds the partials exactly.
      constexpr unsigned kSplits = kBestDraftSplits;
      FlashPrefillAttention128SplitK<kSplits, true>
          <<<dim3(1, 8, kSplits), 128, 0, stream>>>(
              q, k, v, rows, start, window, scale, kv_capacity, nullptr,
              static_cast<float*>(split_scratch), *block_end);
      CheckLaunch("split-K draft flash prefill");
      MergeGlobalSplits<kSplits>
          <<<dim3(static_cast<unsigned>(rows), 32), 128, 0, stream>>>(
              static_cast<const float*>(split_scratch), out);
      CheckLaunch("merge draft flash splits");
    } else if (draft_parallel)
      ParallelAttention128<4, true><<<grid, 4 * kTile, 0, stream>>>(
          q, k, v, out, nullptr, start, window, scale, *block_end, kv_capacity);
    else
      Attention128Kernel<true, true><<<grid, kTile, 0, stream>>>(
          q, k, v, out, start, window, scale, *block_end, kv_capacity);
  } else if (parallel) {
    if (rows <= 2)
      ParallelAttention128<8><<<grid, 8 * kTile, 0, stream>>>(
          q, k, v, out, nullptr, start, window, scale, 0, kv_capacity);
    else
      ParallelAttention128<4><<<grid, 4 * kTile, 0, stream>>>(
          q, k, v, out, nullptr, start, window, scale, 0, kv_capacity);
  } else if (rows >= 6 && rows <= 16 && start >= 255 && split_scratch &&
             (!window || window >= 256)) {
    // Phase 15A: split-K SWA verification flash -- the 64-key tile loop
    // of FlashPrefillAttention128<false> splits over kBestSwaSplits ranges
    // (8 * kBestSwaSplits workgroups instead of 8) and MergeGlobalSplits
    // folds the partials exactly.
    constexpr unsigned kSplits = kBestSwaSplits;
    FlashPrefillAttention128SplitK<kSplits>
        <<<dim3(static_cast<unsigned>((rows + 15) / 16), 8, kSplits), 128, 0,
           stream>>>(q, k, v, rows, start, window, scale, kv_capacity,
                     nullptr, static_cast<float*>(split_scratch));
    CheckLaunch("split-K SWA flash prefill");
    MergeGlobalSplits<kSplits>
        <<<dim3(static_cast<unsigned>(rows), 32), 128, 0, stream>>>(
            static_cast<const float*>(split_scratch), out);
    CheckLaunch("merge SWA flash splits");
  } else if (rows >= 16 || (rows >= 6 && start >= 255))
    // Full 16-row blocks and multi-token verification batches (rows 6..15)
    // take the WMMA flash prefill instead of falling back to 1-wave/head.
    FlashPrefillAttention128<false>
        <<<dim3(static_cast<unsigned>((rows + 15) / 16), 8), 128, 0,
           stream>>>(q, k, v, out, rows, start, window, scale, kv_capacity);
  else
    Attention128Kernel<false, true>
        <<<grid, kTile, 0, stream>>>(q, k, v, out, start, window, scale, 0,
                                     kv_capacity);
  CheckLaunch("tiled FP16 attention");
}

// Phase 13B-1: the eight-KV-head draft route of TiledAttention128 with
// the first position of the round read from `d_start` inside the kernel.
// `n_offset` is the last row of the draft block beyond that position;
// it stays constant per captured width, so the graph survives every
// round. Parallels the draft route of TiledAttention128 exactly.
// split_scratch (Phase 15C, default null) switches rows 6..16 to
// FlashPrefillAttention128SplitK<..., true> + MergeGlobalSplits -- the
// same scratch TiledAttention128's block-end route uses.
void TiledAttention128DraftFromPtr(const float* q, const void* keys,
                                   const void* values, float* out,
                                   std::size_t rows,
                                   const std::size_t* d_start,
                                   std::size_t n_offset, std::size_t window,
                                   float scale, hipStream_t stream,
                                   std::size_t kv_capacity,
                                   void* split_scratch) {
  if (!rows)
    return;
  if (!d_start)
    throw std::invalid_argument("Muse-Glimmer device start required");
  const dim3 grid(static_cast<unsigned>(rows), 32);
  const auto* k = static_cast<const __half2*>(keys);
  const auto* v = static_cast<const __half2*>(values);
  if (rows >= 6 && rows <= 16 && split_scratch &&
      (!window || window >= 256)) {
    // Phase 15C: the draft split-K flash with the first position from the
    // device. A captured graph replays every start: rows 6..16 split the
    // tile loop over kBestDraftSplits ranges instead of reading the
    // window cache once per draft row (the rows 2..5 rounds are already
    // cheap and keep ParallelAttention128<4, true>).
    constexpr unsigned kSplits = kBestDraftSplits;
    FlashPrefillAttention128SplitK<kSplits, true>
        <<<dim3(1, 8, kSplits), 128, 0, stream>>>(
            q, k, v, rows, 0, window, scale, kv_capacity, d_start,
            static_cast<float*>(split_scratch), n_offset);
    CheckLaunch("split-K draft flash prefill from device start");
    MergeGlobalSplits<kSplits>
        <<<dim3(static_cast<unsigned>(rows), 32), 128, 0, stream>>>(
            static_cast<const float*>(split_scratch), out);
    CheckLaunch("merge draft flash splits from device start");
    return;
  }
  ParallelAttention128<4, true><<<grid, 4 * kTile, 0, stream>>>(
      q, k, v, out, d_start, 0, window, scale, n_offset, kv_capacity);
  CheckLaunch("draft tiled attention from device start");
}

// Phase 13B-2: the two-KV-head target route of TiledAttention128 with the
// first position read from `d_start` inside the kernel. Exactly the routes
// a captured append graph may take: rows <= 16, start >= 255, no block end,
// a window of 0 or at least 256. rows <= 2 takes ParallelAttention128<8>,
// rows 3..5 ParallelAttention128<4>, rows 6..16 FlashPrefillAttention128
// -- or FlashPrefillAttention128SplitK when `split_scratch` is set
// (Phase 15A) -- the same kernels and launch geometry TiledAttention128
// uses.
void TiledAttention128TargetFromPtr(const float* q, const void* keys,
                                    const void* values, float* out,
                                    std::size_t rows,
                                    const std::size_t* d_start,
                                    std::size_t window, float scale,
                                    hipStream_t stream,
                                    std::size_t kv_capacity,
                                    void* split_scratch) {
  if (!rows)
    return;
  if (!d_start)
    throw std::invalid_argument("Muse-Glimmer device start required");
  if (rows > 16)
    throw std::invalid_argument(
        "Muse-Glimmer target tiled attention from device start beyond 16 "
        "rows");
  const dim3 grid(static_cast<unsigned>(rows), 32);
  const auto* k = static_cast<const __half2*>(keys);
  const auto* v = static_cast<const __half2*>(values);
  if (rows <= 5) {
    if (rows <= 2)
      ParallelAttention128<8><<<grid, 8 * kTile, 0, stream>>>(
          q, k, v, out, d_start, 0, window, scale, 0, kv_capacity);
    else
      ParallelAttention128<4><<<grid, 4 * kTile, 0, stream>>>(
          q, k, v, out, d_start, 0, window, scale, 0, kv_capacity);
  } else if (split_scratch && (!window || window >= 256)) {
    // Phase 15A: split-K SWA verification flash; a captured graph only
    // exists for rounds of at least 255 tokens, so the device start is
    // always >= 255 on this route.
    constexpr unsigned kSplits = kBestSwaSplits;
    FlashPrefillAttention128SplitK<kSplits>
        <<<dim3(static_cast<unsigned>((rows + 15) / 16), 8, kSplits), 128, 0,
           stream>>>(q, k, v, rows, 0, window, scale, kv_capacity,
                     d_start, static_cast<float*>(split_scratch));
    MergeGlobalSplits<kSplits>
        <<<dim3(static_cast<unsigned>(rows), 32), 128, 0, stream>>>(
            static_cast<const float*>(split_scratch), out);
  } else {
    FlashPrefillAttention128<false>
        <<<dim3(static_cast<unsigned>((rows + 15) / 16), 8), 128, 0,
           stream>>>(q, k, v, out, rows, 0, window, scale, kv_capacity,
                     d_start);
  }
  CheckLaunch("target tiled attention from device start");
}

bool TryAttention128(const float* q, const void* k_cache, const void* v_cache,
                     float* out, std::size_t rows, std::size_t start,
                     std::size_t window, float scale, hipStream_t stream,
                     std::optional<std::size_t> block_end,
                     std::size_t kv_capacity) {
  if (reinterpret_cast<std::uintptr_t>(k_cache) % alignof(__half2) ||
      reinterpret_cast<std::uintptr_t>(v_cache) % alignof(__half2))
    return false;
  if (!rows)
    return true;
  const dim3 grid(static_cast<unsigned>(rows), 32);
  constexpr auto bytes = kTile * kKeyStride * sizeof(__half2);
  const auto* k = static_cast<const __half2*>(k_cache);
  const auto* v = static_cast<const __half2*>(v_cache);
  if (block_end)
    Attention128Kernel<true><<<grid, kTile, bytes, stream>>>(
        q, k, v, out, start, window, scale, *block_end, kv_capacity);
  else
    Attention128Kernel<false>
        <<<grid, kTile, bytes, stream>>>(q, k, v, out, start, window, scale, 0,
                                         kv_capacity);
  CheckLaunch("attention128");
  return true;
}

void Attention(const float* q, const void* k_cache, const void* v_cache,
               float* out, std::size_t rows, std::size_t start,
               std::size_t q_heads, std::size_t kv_heads, std::size_t dim,
               std::size_t window, float scale, bool fp32, hipStream_t stream,
               std::size_t kv_capacity) {
  if (!fp32 && dim == 128 && q_heads == 32 && kv_heads == 2 &&
      TryAttention128(q, k_cache, v_cache, out, rows, start, window, scale,
                      stream, std::nullopt, kv_capacity))
    return;
  AttentionGeneric(q, k_cache, v_cache, out, rows, start, q_heads, kv_heads,
                   dim, window, scale, fp32, stream, kv_capacity);
}

void AttentionGeneric(const float* q, const void* k_cache, const void* v_cache,
                      float* out, std::size_t rows, std::size_t start,
                      std::size_t q_heads, std::size_t kv_heads,
                      std::size_t dim, std::size_t window, float scale,
                      bool fp32, hipStream_t stream,
                      std::size_t kv_capacity) {
  if (!rows)
    return;
  if (dim < kTile || dim > 256 || dim % 32 || q_heads % kv_heads)
    throw std::invalid_argument(
        "Muse-Glimmer GGUF attention: head size must be 64..256 and a "
        "multiple of 32, query heads a multiple of key heads");
  const std::size_t shared =
      (dim + kTile * (dim + 1) + 2 * kTile) * sizeof(float);
  const dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(q_heads));
  if (fp32)
    AttentionKernel<true><<<grid, dim, shared, stream>>>(
        q, k_cache, v_cache, out, start, q_heads, kv_heads, dim, window, scale,
        kv_capacity);
  else
    AttentionKernel<false><<<grid, dim, shared, stream>>>(
        q, k_cache, v_cache, out, start, q_heads, kv_heads, dim, window, scale,
        kv_capacity);
  CheckLaunch("attention");
}

void AttentionLlamaCpuF16(const float* q, const void* k_cache,
                          const void* v_cache, float* out, std::size_t rows,
                          std::size_t start, std::size_t q_heads,
                          std::size_t kv_heads, std::size_t dim,
                          std::size_t window, float scale, hipStream_t stream,
                          std::size_t kv_capacity) {
  if (!rows)
    return;
  if (dim > 256 || (dim & (dim - 1)) || q_heads % kv_heads)
    throw std::invalid_argument(
        "Muse-Glimmer GGUF llama.cpp attention emulation: head size must be a "
        "power of two up to 256");
  const dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(q_heads));
  AttentionLlamaCpuF16Kernel<<<grid, static_cast<unsigned>(dim), 0, stream>>>(
      q, static_cast<const __half*>(k_cache),
      static_cast<const __half*>(v_cache), out, start, q_heads, kv_heads, dim,
      window, scale, kv_capacity);
  CheckLaunch("llama.cpp attention emulation");
}

void SigmoidMul(float* values, const float* gate, std::size_t count,
                hipStream_t stream) {
  if (!count)
    return;
  SigmoidMulKernel<<<PointGrid(count), kPointThreads, 0, stream>>>(values, gate,
                                                                   count);
  CheckLaunch("sigmoid gate");
}

void SwiGlu(float* gate, const float* up, std::size_t count,
            hipStream_t stream) {
  if (!count)
    return;
  SwiGluKernel<<<PointGrid(count), kPointThreads, 0, stream>>>(gate, up, count);
  CheckLaunch("swiglu");
}

void Add(float* inout, const float* other, std::size_t count,
         hipStream_t stream) {
  if (!count)
    return;
  AddKernel<<<PointGrid(count), kPointThreads, 0, stream>>>(inout, other,
                                                            count);
  CheckLaunch("add");
}

void Softcap(float* values, std::size_t count, float scale, float cap,
             hipStream_t stream) {
  if (!count)
    return;
  const float inverse = cap != 0.0F ? 1.0F / cap : 0.0F;
  SoftcapKernel<<<PointGrid(count), kPointThreads, 0, stream>>>(
      values, count, scale, cap, inverse);
  CheckLaunch("softcap");
}

void SoftmaxRows(float* values, std::size_t rows, std::size_t width,
                 hipStream_t stream) {
  if (!rows)
    return;
  SoftmaxRowsKernel<<<rows, kRowThreads, 0, stream>>>(values, width);
  CheckLaunch("softmax");
}

void ArgmaxRows(const float* values, std::size_t rows, std::size_t stride,
                std::size_t width, std::int32_t* out, hipStream_t stream) {
  if (!rows)
    return;
  ArgmaxRowsKernel<<<rows, kRowThreads, 0, stream>>>(values, stride, width,
                                                     out);
  CheckLaunch("argmax");
}

void SoftcapArgmaxRows(float* values, std::size_t rows, std::size_t stride,
                       std::size_t width, float scale, float cap, void* scratch,
                       std::size_t bytes, std::int32_t* ids,
                       hipStream_t stream) {
  if (!rows)
    return;
  constexpr auto tile = kArgmaxItems * kRowThreads;
  if (!width || width > stride ||
      width > std::numeric_limits<std::int32_t>::max())
    throw std::invalid_argument("invalid verification vocabulary");
  const auto count = (width + tile - 1) / tile;
  if (!scratch || width <= tile || count > bytes / sizeof(LogitWinner) / rows ||
      stride > std::numeric_limits<unsigned>::max() / rows) {
    Softcap(values, rows * stride, scale, cap, stream);
    ArgmaxRows(values, rows, stride, width, ids, stream);
    return;
  }
  auto* winners = static_cast<LogitWinner*>(scratch);
  const float inverse = cap != 0.0F ? 1.0F / cap : 0.0F;
  const auto tiles = static_cast<unsigned>(count);
  SplitArgmax<<<dim3(tiles, static_cast<unsigned>(rows)), kRowThreads, 0,
                stream>>>(values, static_cast<unsigned>(width),
                          static_cast<unsigned>(stride), scale, cap, inverse,
                          winners);
  CheckLaunch("softcap tile winners");
  MergeArgmax<<<rows, kRowThreads, 0, stream>>>(winners, tiles, ids);
  CheckLaunch("softcap row winners");
}

namespace {
// At most 78 uniform groups in a 1.5 target row. A workgroup reads an
// entire row before any writes to the same storage. Each group consumes
// 136 of its original 144 bytes, leaving the row stride and claim intact.
constexpr unsigned kCompactGroups = 19968 / 256;
__global__ void CompactQ4(kq::Q4KBlock* src, unsigned groups) {
  auto* row = src + blockIdx.x * groups;
  const unsigned t = threadIdx.x;
  __shared__ float2 factors[kCompactGroups];
  __shared__ uint4 payload[kCompactGroups * 8];
  for (unsigned j = t; j < groups * 8; j += blockDim.x)
    payload[j] = reinterpret_cast<const uint4*>(row[j / 8].qs)[j % 8];
  if (t < groups) {
    const auto& b = row[t];
    factors[t] = {kq::KqHalfToFloat(b.d) * float(b.scales[0] & 63u),
                  kq::KqHalfToFloat(b.dmin) * float(b.scales[4] & 63u)};
  }
  __syncthreads();
  for (unsigned j = t; j < groups * 8; j += blockDim.x)
    reinterpret_cast<uint4*>(row)[j] = payload[j];
  if (t < groups)
    reinterpret_cast<float2*>(row)[groups * 16 + t] = factors[t];
}

// One wave per output, preserving every sub16 product, activation sum
// and descending butterfly from the canonical GEMV.
template<bool Compact>
__global__ __launch_bounds__(128) void UniformQ4Gemv(const kq::Q4KBlock* w,
                                                     const float* x, float* y,
                                                     unsigned k) {
  // Match the contraction policy of the vendored single-row GEMV.
#pragma clang fp contract(on)
  const unsigned lane = threadIdx.x % 32;
  const unsigned row = blockIdx.x * 4 + threadIdx.x / 32;
  float total = 0.F;
  for (unsigned sub = lane; sub < k / 16; sub += 32) {
    kq::QuantSub16 block;
    if constexpr (Compact)
      kq::DecodeCompactQ4(w, row * (k / 256) * sizeof(kq::Q4KBlock), k, sub,
                          block);
    else
      kq::DecodeQuantSub16<true, true>(kq::GgmlType::kQ4_K, w + row * (k / 256),
                                       sub, block);
    float dot = 0.F, sum = 0.F;
#pragma unroll
    for (unsigned j = 0; j < 16; ++j) {
      const auto v = x[sub * 16 + j];
      sum += v;
      dot += float(block.q[j]) * v;
    }
    total += block.scale * dot - block.offset * sum;
  }
  for (int off = 16; off; off /= 2)
    total += __shfl_xor(total, off);
  if (!lane)
    y[row] = total;
}

// The shape checks of every K-quant launch (the kernels index in 32 bits).
void CheckKQuantShape(QuantType type, std::size_t m, std::size_t k) {
  if (!IsBlockType(type))
    throw std::invalid_argument(
        "Muse-Glimmer GGUF: the K-quant product takes block formats only");
  const auto row_bytes = RowBytes(type, k);
  constexpr auto limit = std::numeric_limits<std::uint32_t>::max();
  if (!row_bytes || !m || m > limit / row_bytes || m > limit / 64 ||
      k > limit / 64)
    throw std::invalid_argument(
        "Muse-Glimmer GGUF: K-quant product shape outside 32-bit indexing");
}

bool CompactShape(const void* w, QuantType type, std::size_t m, std::size_t k) {
  return w && reinterpret_cast<std::uintptr_t>(w) % 16 == 0 &&
         type == QuantType::kQ4_K && m && m <= 19968 && m % 16 == 0 &&
         (k == 4096 || k == 6656 || k == 19968);
}

// A compact layer cannot fall back to a reader of canonical GGUF bytes.
void CheckLayout(GgufLayout layout, bool uniform_q4, const void* w,
                 QuantType type, std::size_t m, std::size_t k) {
  if (layout == GgufLayout::kCanonical)
    return;
  if (layout != GgufLayout::kCompact || !uniform_q4 ||
      !CompactShape(w, type, m, k))
    throw std::invalid_argument(
        "Muse-Glimmer GGUF: invalid FP32 weight layout");
}

// Phase 7: the Q4_0 DFlash-2 drafter product. block_q4_0 is
// {__half d; unsigned char qs[16];}, 18 bytes, 32 weights per block: the
// low nibble qs[j] & 15 is weight j, the high nibble qs[j] >> 4 is weight
// j + 16, and value = (nibble - 8) * __half2float(d). The vendored
// kernels have no Q4_0 decode, so the Q4_0 route below is the whole
// product; the target models never store it (ToKernelType refuses it
// there).
struct Q4_0Block {
  __half d;
  unsigned char qs[16];
};
static_assert(sizeof(Q4_0Block) == 18, "block_q4_0 must be 18 bytes");

// One wave per output row of a block of two waves: 32 lanes stride the
// row's 32-weight blocks, so each lane's x reads walk the row and the
// wave's weight reads sweep the matrix contiguously. The reduction is a
// fixed 32-lane tree and every row keeps its own lane order, so a row's
// bits do not depend on the launch shape.
__global__ void Q4_0MatmulKernel(const Q4_0Block* __restrict__ w,
                                 const float* __restrict__ x, float* y,
                                 std::size_t m, std::size_t blocks) {
  const unsigned lane = threadIdx.x & 31U;
  const unsigned wave = threadIdx.x >> 5;
  const std::size_t out = static_cast<std::size_t>(blockIdx.x) * 2 + wave;
  const std::size_t row = blockIdx.y;
  if (out >= m)
    return;
  const float* xv = x + row * (blocks * 32);
  const Q4_0Block* row_blocks = w + out * blocks;
  float acc = 0.F;
  for (std::size_t b = lane; b < blocks; b += 32) {
    const auto& block = row_blocks[b];
    const float d = __half2float(block.d);
    // The blocks are 18 bytes apart, so the nibble bytes are not word
    // aligned; the memcpy keeps every load well formed.
    std::uint32_t packed[4];
    __builtin_memcpy(packed, block.qs, 16);
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
      const unsigned word = packed[i];
#pragma unroll
      for (unsigned octet = 0; octet < 4; ++octet) {
        const unsigned byte = (word >> (8 * octet)) & 0xFFU;
        const std::size_t base = b * 32 + i * 4 + octet;
        acc += (static_cast<float>(static_cast<int>(byte & 0x0FU) - 8)) * d *
               xv[base];
        acc += (static_cast<float>(static_cast<int>(byte >> 4) - 8)) * d *
               xv[base + 16];
      }
    }
  }
#pragma unroll
  for (unsigned step = 16; step; step >>= 1)
    acc += __shfl_xor(acc, step, 32);
  if (lane == 0)
    y[row * m + out] = acc;
}

// Phase 8: the register-tiled multi-row product. One wave still owns one
// output row and every row keeps the GEMV's lane order and term order, but
// the wave carries TileRows activation rows at once: each decoded weight
// multiplies TileRows accumulators before the next block is fetched, so the
// matrix is read once per TileRows rows instead of once per row. The product
// is therefore bit for bit the GEMV's, and the row guard below lets one
// launch cover any row count (the clamped rows recompute the last valid row
// and are never written).
template<unsigned TileRows>
__global__ void Q4_0TiledMatmulKernel(const Q4_0Block* __restrict__ w,
                                      const float* __restrict__ x, float* y,
                                      std::size_t m, std::size_t blocks,
                                      std::size_t rows) {
  const unsigned lane = threadIdx.x & 31U;
  const unsigned wave = threadIdx.x >> 5;
  const std::size_t out = static_cast<std::size_t>(blockIdx.x) * 2 + wave;
  const std::size_t row0 = static_cast<std::size_t>(blockIdx.y) * TileRows;
  if (out >= m)
    return;
  const Q4_0Block* row_blocks = w + out * blocks;
  const std::size_t width = blocks * 32;
  const float* xr[TileRows];
#pragma unroll
  for (unsigned t = 0; t < TileRows; ++t) {
    const std::size_t row = row0 + t < rows ? row0 + t : rows - 1;
    xr[t] = x + row * width;
  }
  float acc[TileRows];
#pragma unroll
  for (unsigned t = 0; t < TileRows; ++t)
    acc[t] = 0.F;
  for (std::size_t b = lane; b < blocks; b += 32) {
    const auto& block = row_blocks[b];
    const float d = __half2float(block.d);
    // The blocks are 18 bytes apart, so the nibble bytes are not word
    // aligned; the memcpy keeps every load well formed.
    std::uint32_t packed[4];
    __builtin_memcpy(packed, block.qs, 16);
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
      const unsigned word = packed[i];
#pragma unroll
      for (unsigned octet = 0; octet < 4; ++octet) {
        const unsigned byte = (word >> (8 * octet)) & 0xFFU;
        const std::size_t base = b * 32 + i * 4 + octet;
        const float lo =
            static_cast<float>(static_cast<int>(byte & 0x0FU) - 8) * d;
        const float hi =
            static_cast<float>(static_cast<int>(byte >> 4) - 8) * d;
#pragma unroll
        for (unsigned t = 0; t < TileRows; ++t)
          acc[t] += lo * xr[t][base];
#pragma unroll
        for (unsigned t = 0; t < TileRows; ++t)
          acc[t] += hi * xr[t][base + 16];
      }
    }
  }
#pragma unroll
  for (unsigned step = 16; step; step >>= 1)
#pragma unroll
    for (unsigned t = 0; t < TileRows; ++t)
      acc[t] += __shfl_xor(acc[t], step, 32);
  if (lane == 0) {
#pragma unroll
    for (unsigned t = 0; t < TileRows; ++t)
      if (row0 + t < rows)
        y[(row0 + t) * m + out] = acc[t];
  }
}

// Phase 8: the matrix-core product for wide batches. One block covers
// 16 * RowTiles activation rows and 64 output columns with four waves: each
// wave owns 16 columns and every RowTiles 16-row fragments, and one chunk of
// two Q4_0 blocks (64 weights) is decoded into the LDS tiles once, so the
// matrix is read once per 16 * RowTiles rows. The Q4_0 weights and the
// activations round to binary16 for the cores while the accumulation stays
// FP32, so the product tracks the FP32 reference within FP16 rounding
// instead of bit for bit. The fragment and operand mapping is the flash
// attention kernel's: lane n carries A row / B column n, and the fragment's
// eight values are the rows 2 * i + halfId of its column.
template<unsigned RowTiles, bool AtomicOut = false>
__global__ void Q4_0WmmaKernel(const Q4_0Block* __restrict__ w,
                               const float* __restrict__ x,
                               float* __restrict__ y, std::size_t m,
                               std::size_t blocks, std::size_t rows,
                               std::size_t chunk_step = 0) {
  // 34 halves2 per row keep the fragment loads clear of LDS bank
  // conflicts, as in the attention tiles above.
  __shared__ __half2 aTile[16 * RowTiles][34];
  __shared__ __half2 bTile[4][16][34];
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31;
  const unsigned wave = tid >> 5;
  const unsigned n = lane & 15;
  const unsigned halfId = lane >> 4;
  const std::size_t row0 = std::size_t(blockIdx.y) * (16 * RowTiles);
  const std::size_t col0 = std::size_t(blockIdx.x) * 64;
  const std::size_t lastRow =
      rows - 1 < row0 + 16 * RowTiles - 1 ? rows - 1 : row0 + 16 * RowTiles - 1;
  const std::size_t lastCol = m - 1 < col0 + 63 ? m - 1 : col0 + 63;
  const std::size_t width = blocks * 32;
  const std::size_t total_chunks = (blocks + 1) / 2;
  const std::size_t chunk_start =
      AtomicOut ? std::size_t(blockIdx.z) * chunk_step : 0;
  const std::size_t chunk_end =
      AtomicOut
          ? (chunk_start + chunk_step < total_chunks ? chunk_start + chunk_step
                                                     : total_chunks)
          : total_chunks;
  f32x8 acc[RowTiles];
#pragma unroll
  for (unsigned rt = 0; rt < RowTiles; ++rt)
#pragma unroll
    for (unsigned j = 0; j < 8; ++j)
      acc[rt][j] = 0.F;
  for (std::size_t chunk = chunk_start; chunk < chunk_end; ++chunk) {
    const std::size_t blk0 = chunk * 2;
    // The tail chunk of an odd block count carries a single Q4_0 block.
    const unsigned nblk = blk0 + 1 < blocks ? 2 : 1;
    const unsigned shift = nblk == 2 ? 5 : 4;
#pragma unroll 4
    for (unsigned h = tid; h < 16 * RowTiles * nblk * 16; h += 128) {
      const unsigned row = h >> shift;
      const unsigned c2 = h & ((1u << shift) - 1);
      const std::size_t src = row0 + row < rows ? row0 + row : lastRow;
      const float2 pair =
          reinterpret_cast<const float2*>(x + src * width + blk0 * 32)[c2];
      aTile[row][c2] = __floats2half2_rn(pair.x, pair.y);
    }
    // One Q4_0 block per thread: thread t decodes output row t & 63 of the
    // chunk's block t >> 6 into the LDS slice of the wave owning that row.
    if ((tid >> 6) < nblk) {
      const unsigned wrow = tid & 63;
      const std::size_t src = col0 + wrow < m ? col0 + wrow : lastCol;
      const auto& block = w[src * blocks + blk0 + (tid >> 6)];
      const float d = __half2float(block.d);
      std::uint32_t packed[4];
      __builtin_memcpy(packed, block.qs, 16);
      __half hv[32];
#pragma unroll
      for (unsigned i = 0; i < 4; ++i) {
        const unsigned word = packed[i];
#pragma unroll
        for (unsigned octet = 0; octet < 4; ++octet) {
          const unsigned byte = (word >> (8 * octet)) & 0xFFU;
          const std::size_t lo = i * 4 + octet;
          hv[lo] = __float2half(
              static_cast<float>(static_cast<int>(byte & 0x0FU) - 8) * d);
          hv[lo + 16] = __float2half(
              static_cast<float>(static_cast<int>(byte >> 4) - 8) * d);
        }
      }
      __half2* dst = &bTile[wrow >> 4][wrow & 15][(tid >> 6) * 16];
#pragma unroll
      for (unsigned c2 = 0; c2 < 16; ++c2)
        dst[c2] = __halves2half2(hv[2 * c2], hv[2 * c2 + 1]);
    }
    __syncthreads();
    for (unsigned kt = 0; kt < nblk * 2; ++kt) {
      const f16x16 b = WmmaRow(&bTile[wave][n][kt * 8]);
#pragma unroll
      for (unsigned rt = 0; rt < RowTiles; ++rt) {
        const f16x16 a = WmmaRow(&aTile[rt * 16 + n][kt * 8]);
        acc[rt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[rt]);
      }
    }
    __syncthreads();
  }
  const std::size_t col = col0 + wave * 16 + n;
  if (col >= m)
    return;
#pragma unroll
  for (unsigned rt = 0; rt < RowTiles; ++rt)
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      const std::size_t row = row0 + rt * 16 + 2 * i + halfId;
      if (row < rows) {
        if constexpr (AtomicOut)
          atomicAdd(&y[row * m + col], acc[rt][i]);
        else
          y[row * m + col] = acc[rt][i];
      }
    }
}

// Phase 8: the row-count dispatch. One row keeps the GEMV, whose bits are
// the contract; two to sixteen rows take the register-tiled product, which
// reads the matrix once and is bit for bit the GEMV's; wider batches take
// the matrix cores, which trade the last bits for FP16 operands, or the
// tiled product when the block count is odd and the cores' two-block
// chunks would overrun the row.
void Q4_0Matmul(const void* w, const float* x, float* y, std::size_t m,
                std::size_t k, std::size_t rows, hipStream_t stream) {
  if (!rows)
    return;
  const std::size_t blocks = k / 32;
  const Q4_0Block* weights = static_cast<const Q4_0Block*>(w);
  if (rows == 1) {
    const dim3 grid(static_cast<unsigned>((m + 1) / 2), 1);
    Q4_0MatmulKernel<<<grid, 64, 0, stream>>>(weights, x, y, m, blocks);
  } else if (k % 64 == 0) {
    const unsigned tile = rows <= 16 ? 16 : (rows <= 32 ? 32 : 64);
    const dim3 grid(static_cast<unsigned>((m + 63) / 64),
                    static_cast<unsigned>((rows + tile - 1) / tile));
    if (tile == 16 && m <= 4096 && blocks >= 32) {
      const std::size_t total_chunks = (blocks + 1) / 2;
      const std::size_t target_splits = m <= 512 ? 8 : 4;
      const std::size_t step =
          (total_chunks + target_splits - 1) / target_splits;
      const std::size_t splits = (total_chunks + step - 1) / step;
      native::Check(hipMemsetAsync(y, 0, rows * m * sizeof(float), stream),
                    "zero Q4_0 split-K output");
      const dim3 split_grid(static_cast<unsigned>((m + 63) / 64), 1,
                            static_cast<unsigned>(splits));
      Q4_0WmmaKernel<1, true><<<split_grid, 128, 0, stream>>>(
          weights, x, y, m, blocks, rows, step);
    } else if (tile == 16)
      Q4_0WmmaKernel<1><<<grid, 128, 0, stream>>>(weights, x, y, m, blocks,
                                                  rows);
    else if (tile == 32)
      Q4_0WmmaKernel<2><<<grid, 128, 0, stream>>>(weights, x, y, m, blocks,
                                                  rows);
    else
      Q4_0WmmaKernel<4><<<grid, 128, 0, stream>>>(weights, x, y, m, blocks,
                                                  rows);
  } else if (rows <= 16) {
    const dim3 grid(static_cast<unsigned>((m + 1) / 2), 1);
    switch (rows) {
      case 2:
        Q4_0TiledMatmulKernel<2><<<grid, 64, 0, stream>>>(weights, x, y, m,
                                                          blocks, rows);
        break;
      case 3:
        Q4_0TiledMatmulKernel<3><<<grid, 64, 0, stream>>>(weights, x, y, m,
                                                          blocks, rows);
        break;
      case 4:
        Q4_0TiledMatmulKernel<4><<<grid, 64, 0, stream>>>(weights, x, y, m,
                                                          blocks, rows);
        break;
      case 5:
        Q4_0TiledMatmulKernel<5><<<grid, 64, 0, stream>>>(weights, x, y, m,
                                                          blocks, rows);
        break;
      case 6:
        Q4_0TiledMatmulKernel<6><<<grid, 64, 0, stream>>>(weights, x, y, m,
                                                          blocks, rows);
        break;
      case 7:
        Q4_0TiledMatmulKernel<7><<<grid, 64, 0, stream>>>(weights, x, y, m,
                                                          blocks, rows);
        break;
      case 8:
        Q4_0TiledMatmulKernel<8><<<grid, 64, 0, stream>>>(weights, x, y, m,
                                                          blocks, rows);
        break;
      case 9:
        Q4_0TiledMatmulKernel<9><<<grid, 64, 0, stream>>>(weights, x, y, m,
                                                          blocks, rows);
        break;
      case 10:
        Q4_0TiledMatmulKernel<10><<<grid, 64, 0, stream>>>(weights, x, y, m,
                                                           blocks, rows);
        break;
      case 11:
        Q4_0TiledMatmulKernel<11><<<grid, 64, 0, stream>>>(weights, x, y, m,
                                                           blocks, rows);
        break;
      case 12:
        Q4_0TiledMatmulKernel<12><<<grid, 64, 0, stream>>>(weights, x, y, m,
                                                           blocks, rows);
        break;
      case 13:
        Q4_0TiledMatmulKernel<13><<<grid, 64, 0, stream>>>(weights, x, y, m,
                                                           blocks, rows);
        break;
      case 14:
        Q4_0TiledMatmulKernel<14><<<grid, 64, 0, stream>>>(weights, x, y, m,
                                                           blocks, rows);
        break;
      case 15:
        Q4_0TiledMatmulKernel<15><<<grid, 64, 0, stream>>>(weights, x, y, m,
                                                           blocks, rows);
        break;
      case 16:
        Q4_0TiledMatmulKernel<16><<<grid, 64, 0, stream>>>(weights, x, y, m,
                                                           blocks, rows);
        break;
      default:
        break;
    }
  } else {
    const dim3 grid(static_cast<unsigned>((m + 1) / 2),
                    static_cast<unsigned>((rows + 15) / 16));
    Q4_0TiledMatmulKernel<16><<<grid, 64, 0, stream>>>(weights, x, y, m,
                                                       blocks, rows);
  }
  CheckLaunch("Q4_0 product");
}

// Phase 12: the Q6_K matrix-core product. One Q6_K block holds 256
// weights in four sub-blocks of sixteen; a chunk of four sub-blocks is
// 64 weights -- the matrix core's four 16-wide k-steps -- and one block
// of this kernel computes 64 output columns x 16 * RowTiles rows. The
// matrix is read once per 16 * RowTiles rows. The Q6_K weights (an
// int8 in [-32, 31] times a binary16 scale, no offset) and the
// activations round to binary16 for the cores while the accumulation
// stays FP32, so the product tracks the FP32 reference within FP16
// rounding instead of bit for bit. The fragment and operand mapping is
// Q4_0WmmaKernel's: lane n carries A row / B column n, and the
// fragment's eight values are the rows 2 * i + halfId of its column.
template<unsigned RowTiles, bool AtomicOut = false>
__global__ void Q6KWmmaKernel(const kq::Q6KBlock* __restrict__ w,
                               const float* __restrict__ x,
                               float* __restrict__ y, std::size_t m,
                               std::size_t blocks, std::size_t rows,
                               std::size_t chunk_step = 0) {
  // 34 halves2 per row keep the fragment loads clear of LDS bank
  // conflicts, as in the Q4_0 product above.
  __shared__ __half2 aTile[16 * RowTiles][34];
  __shared__ __half2 bTile[4][16][34];
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31;
  const unsigned wave = tid >> 5;
  const unsigned n = lane & 15;
  const unsigned halfId = lane >> 4;
  const std::size_t row0 = std::size_t(blockIdx.y) * (16 * RowTiles);
  const std::size_t col0 = std::size_t(blockIdx.x) * 64;
  const std::size_t lastRow =
      rows - 1 < row0 + 16 * RowTiles - 1 ? rows - 1 : row0 + 16 * RowTiles - 1;
  const std::size_t lastCol = m - 1 < col0 + 63 ? m - 1 : col0 + 63;
  const std::size_t width = blocks * 256;
  const std::size_t total_chunks = blocks * 4;
  const std::size_t chunk_start =
      AtomicOut ? std::size_t(blockIdx.z) * chunk_step : 0;
  const std::size_t chunk_end =
      AtomicOut
          ? (chunk_start + chunk_step < total_chunks ? chunk_start + chunk_step
                                                     : total_chunks)
          : total_chunks;
  f32x8 acc[RowTiles];
#pragma unroll
  for (unsigned rt = 0; rt < RowTiles; ++rt)
#pragma unroll
    for (unsigned j = 0; j < 8; ++j)
      acc[rt][j] = 0.F;
  for (std::size_t chunk = chunk_start; chunk < chunk_end; ++chunk) {
    const std::size_t k_base = chunk * 64;
#pragma unroll 4
    for (unsigned h = tid; h < 16 * RowTiles * 32; h += 128) {
      const unsigned row = h >> 5;
      const unsigned c2 = h & 31;
      const std::size_t src = row0 + row < rows ? row0 + row : lastRow;
      const float2 pair =
          reinterpret_cast<const float2*>(x + src * width + k_base)[c2];
      aTile[row][c2] = __floats2half2_rn(pair.x, pair.y);
    }
    // The chunk's 64 weights of every one of the block's 64 columns: the
    // 128 threads split as column t & 63 x weight half t >> 6, each
    // thread decoding two sixteen-value sub-blocks (32 weights) into the
    // LDS slice of the wave owning that column.
    {
      const unsigned wrow = tid & 63;
      const unsigned h = tid >> 6;
      const std::size_t src = col0 + wrow < m ? col0 + wrow : lastCol;
      const std::size_t sub_base = chunk * 4 + h * 2;
      kq::QuantSub16 sub0;
      kq::QuantSub16 sub1;
      kq::DecodeQuantSub16(kq::GgmlType::kQ6_K, w + src * blocks, sub_base,
                           sub0);
      kq::DecodeQuantSub16(kq::GgmlType::kQ6_K, w + src * blocks, sub_base + 1,
                           sub1);
      // Q6_K carries no offset: value = q * scale, q an int8 in
      // [-32, 31], so the pair conversion needs no bias term.
      __half2* dst = &bTile[wrow >> 4][wrow & 15][h * 16];
#pragma unroll
      for (unsigned j = 0; j < 8; ++j)
        dst[j] =
            __floats2half2_rn(sub0.scale * static_cast<float>(sub0.q[2 * j]),
                              sub0.scale * static_cast<float>(sub0.q[2 * j + 1]));
#pragma unroll
      for (unsigned j = 0; j < 8; ++j)
        dst[8 + j] =
            __floats2half2_rn(sub1.scale * static_cast<float>(sub1.q[2 * j]),
                              sub1.scale * static_cast<float>(sub1.q[2 * j + 1]));
    }
    __syncthreads();
    for (unsigned kt = 0; kt < 4; ++kt) {
      const f16x16 b = WmmaRow(&bTile[wave][n][kt * 8]);
#pragma unroll
      for (unsigned rt = 0; rt < RowTiles; ++rt) {
        const f16x16 a = WmmaRow(&aTile[rt * 16 + n][kt * 8]);
        acc[rt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[rt]);
      }
    }
    __syncthreads();
  }
  const std::size_t col = col0 + wave * 16 + n;
  if (col >= m)
    return;
#pragma unroll
  for (unsigned rt = 0; rt < RowTiles; ++rt)
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      const std::size_t row = row0 + rt * 16 + 2 * i + halfId;
      if (row < rows) {
        if constexpr (AtomicOut)
          atomicAdd(&y[row * m + col], acc[rt][i]);
        else
          y[row * m + col] = acc[rt][i];
      }
    }
}

// Phase 12: the Q6_K row-count dispatch. Two to sixteen rows take one
// row tile, up to thirty-two two, up to sixty-four four; small m with
// enough chunks (a Q6_K block covers 256 weights, so k >= 2048 is eight)
// splits the chunks across the grid's z axis and sums the partials with
// atomics over a zeroed output, as the Q4_0 dispatch does.
void Q6_KWmmaMatmul(const void* w, const float* x, float* y, std::size_t m,
                    std::size_t k, std::size_t rows, hipStream_t stream) {
  if (!rows)
    return;
  const std::size_t blocks = k / 256;
  const kq::Q6KBlock* weights = static_cast<const kq::Q6KBlock*>(w);
  const unsigned tile = rows <= 16 ? 16 : (rows <= 32 ? 32 : 64);
  const dim3 grid(static_cast<unsigned>((m + 63) / 64),
                  static_cast<unsigned>((rows + tile - 1) / tile));
  if (tile == 16 && m <= 4096 && blocks >= 8) {
    const std::size_t total_chunks = blocks * 4;
    const std::size_t target_splits = m <= 512 ? 8 : 4;
    const std::size_t step = (total_chunks + target_splits - 1) / target_splits;
    const std::size_t splits = (total_chunks + step - 1) / step;
    native::Check(hipMemsetAsync(y, 0, rows * m * sizeof(float), stream),
                  "zero Q6_K split-K output");
    const dim3 split_grid(static_cast<unsigned>((m + 63) / 64), 1,
                          static_cast<unsigned>(splits));
    Q6KWmmaKernel<1, true><<<split_grid, 128, 0, stream>>>(weights, x, y, m,
                                                           blocks, rows, step);
  } else if (tile == 16) {
    Q6KWmmaKernel<1><<<grid, 128, 0, stream>>>(weights, x, y, m, blocks, rows);
  } else if (tile == 32) {
    Q6KWmmaKernel<2><<<grid, 128, 0, stream>>>(weights, x, y, m, blocks, rows);
  } else {
    Q6KWmmaKernel<4><<<grid, 128, 0, stream>>>(weights, x, y, m, blocks, rows);
  }
  CheckLaunch("Q6_K product");
}
}  // namespace

void ProjectAttention(const std::array<GgufDeviceTensor, 4>& weights,
                      const float* input, const std::array<float*, 4>& outputs,
                      std::size_t width, hipStream_t stream) {
  kq::AttentionQ4 a;
  for (unsigned i = 0; i < 4; ++i) {
    const auto& w = weights[i];
    if (w.layout != GgufLayout::kCompact ||
        !CompactShape(w.data, w.type, w.rows, w.cols) || w.cols != a.kInput ||
        w.rows != (i < 2 ? a.kQuery : a.kKey) ||
        w.row_bytes != RowBytes(w.type, w.cols) || !outputs[i] || !input)
      throw std::invalid_argument("invalid compact attention projection");
    a.weights[i] = w.data;
    a.outputs[i] = outputs[i];
  }
  if (width == 16 || width == 64)
    kq::LaunchAttentionQ4Full(a, input, width == 64, stream);
  else if (width == 4 || width == 5 || width == 8 || width == 9)
    kq::LaunchAttentionQ4Rows(a, input, width, stream);
  else
    throw std::invalid_argument("invalid compact attention width");
  CheckLaunch("grouped attention projections");
}

void ProjectSwiGlu(const GgufDeviceTensor& gate, const GgufDeviceTensor& up,
                   const float* input, float* output, std::size_t width,
                   hipStream_t stream) {
  if (!input || reinterpret_cast<std::uintptr_t>(input) % 16 || !output)
    throw std::invalid_argument("invalid compact SwiGLU buffers");
  for (const auto* w : {&gate, &up}) {
    if (w->layout != GgufLayout::kCompact || w->rows != 19968 ||
        w->cols != 6656 || !CompactShape(w->data, w->type, w->rows, w->cols) ||
        w->row_bytes != RowBytes(w->type, w->cols))
      throw std::invalid_argument("invalid compact SwiGLU projection");
  }
  if (width == 16 || width == 64)
    kq::LaunchSwiGLUFull(gate.data, up.data, input, output, width == 64,
                         stream);
  else if (width == 4 || width == 5 || width == 8 || width == 9)
    kq::LaunchSwiGLURows(gate.data, up.data, input, output, width, stream);
  else
    throw std::invalid_argument("invalid compact SwiGLU width");
  CheckLaunch("compact SwiGLU projections");
}

void RepackCompact(void* data, const GgufDeviceTensor& t, hipStream_t stream) {
  CheckKQuantShape(t.type, t.rows, t.cols);
  if (t.data != data || t.layout != GgufLayout::kCanonical ||
      !CompactShape(data, t.type, t.rows, t.cols) ||
      t.row_bytes != RowBytes(t.type, t.cols))
    throw std::invalid_argument(
        "Muse-Glimmer GGUF: invalid compact Q4_K layer");
  CompactQ4<<<t.rows, 256, 0, stream>>>(static_cast<kq::Q4KBlock*>(data),
                                        t.cols / 256);
  CheckLaunch("repack compact Q4_K");
}

void KQuantMatmul(QuantType type, const void* w, const float* x, float* y,
                  std::size_t m, std::size_t k, std::size_t rows, bool grouped,
                  hipStream_t stream, bool uniform_q4, GgufLayout layout) {
  CheckKQuantShape(type, m, k);
  CheckLayout(layout, uniform_q4, w, type, m, k);
  if (rows % gguf_plan::kGroupRows)
    throw std::invalid_argument(
        "Muse-Glimmer GGUF: K-quant product rows must be a multiple of 16");
  if (type == QuantType::kQ4_0) {
    Q4_0Matmul(w, x, y, m, k, rows, stream);
    return;
  }
  // Phase 12: the Q6_K matrix-core product. Canonical layout only, a whole
  // number of 256-weight blocks, and only where WMMA beats the wave64
  // scalar baseline: narrow m <= 4096 (attn_v, split-K, 2.1-2.4x faster
  // from rows >= 6) or wider batches rows >= 32 (1.22-1.30x faster);
  // rows 6..16 on large m (ffn_down / output.weight) stay on wave64.
  if (type == QuantType::kQ6_K && layout == GgufLayout::kCanonical &&
      k % 256 == 0 && ((m <= 4096 && rows >= 6) || rows >= 32)) {
    Q6_KWmmaMatmul(w, x, y, m, k, rows, stream);
    return;
  }
  const auto kernel_type = ToKernelType(type);
  std::size_t done = 0;
  while (done < rows) {
    const bool four = grouped && rows - done >= 4 * gguf_plan::kGroupRows;
    const std::size_t groups = four ? 4 : 1;
    if (uniform_q4 && type == QuantType::kQ4_K)
      kq::LaunchUniformQ4Wave64(w, x + done * k, y + done * m, m, k, stream,
                                groups, layout == GgufLayout::kCompact);
    else
      kq::LaunchKQuantSixteenWave64(kernel_type, w, x + done * k, y + done * m,
                                    m, k, stream, groups);
    CheckLaunch("k-quant product");
    done += groups * gguf_plan::kGroupRows;
  }
}

// ---- M4 (verify) ----
void KQuantRows(QuantType type, const void* w, const float* x, float* y,
                std::size_t m, std::size_t k, std::size_t width,
                hipStream_t stream) {
  CheckKQuantShape(type, m, k);
  if (width != 4 && width != 8 &&
      !(type == QuantType::kQ4_K && (width == 5 || width == 9)))
    throw std::invalid_argument(
        "Muse-Glimmer GGUF: unsupported narrow K-quant width for this type");
  kq::LaunchKQuantRowsWave64(ToKernelType(type), w, x, y, m, k, stream, width);
  CheckLaunch("narrow k-quant product");
}

void KQuantMatmul(QuantType type, const void* w, const float* x, float* y,
                  std::size_t m, std::size_t k, std::size_t rows,
                  const MatmulRoute& route, hipStream_t stream) {
  if (!rows)
    return;
  if (type == QuantType::kQ4_0) {
    // Phase 7: the Q4_0 drafter product. Every row count takes the one
    // kernel (no GEMV or narrow split: its row bits do not depend on the
    // row count), and the layout stays canonical.
    CheckKQuantShape(type, m, k);
    CheckLayout(route.layout, route.uniform_q4, w, type, m, k);
    Q4_0Matmul(w, x, y, m, k, rows, stream);
    return;
  }
  // Phase 12: Q6_K takes WMMA only where it beats wave64 (narrow m <= 4096
  // from rows >= 6 via split-K, or rows >= 32); rows 6..15 on large m
  // stay on the wave64 scalar baseline.
  if (type == QuantType::kQ6_K && route.layout == GgufLayout::kCanonical &&
      k % 256 == 0 && ((m <= 4096 && rows >= 6) || rows >= 32)) {
    CheckKQuantShape(type, m, k);
    Q6_KWmmaMatmul(w, x, y, m, k, rows, stream);
    return;
  }
  // The GEMV keeps the batch kernel's order (gguf_kquant_cpu; "GEMV bits
  // same" on the device; Q8_0 since 0.4.0). One Q8_0 row still takes the
  // narrow or the sixteen-row launch in this route (unchanged from M4).
  const bool gemv = route.gemv && type != QuantType::kQ8_0;
  const auto width = gguf_plan::LaunchWidth(rows, gemv, route.narrow, type);
  if (width >= gguf_plan::kGroupRows)
    return KQuantMatmul(type, w, x, y, m, k, gguf_plan::PaddedRows(rows),
                        route.grouped, stream, route.uniform_q4, route.layout);
  CheckLayout(route.layout, route.uniform_q4, w, type, m, k);
  const bool compact = route.layout == GgufLayout::kCompact;
  if (route.uniform_q4 && type == QuantType::kQ4_K && k % 512 == 0 &&
      (compact || width == 8 || width == 9 || (width == 1 && m % 4 == 0))) {
    CheckKQuantShape(type, m, k);
    if (width == 1) {
      const auto* blocks = static_cast<const kq::Q4KBlock*>(w);
      if (compact)
        UniformQ4Gemv<true><<<m / 4, 128, 0, stream>>>(blocks, x, y, k);
      else
        UniformQ4Gemv<false><<<m / 4, 128, 0, stream>>>(blocks, x, y, k);
    } else {
      kq::LaunchUniformRowsWave64(w, x, y, m, k, stream, width, compact);
    }
    return CheckLaunch("uniform Q4_K product");
  }
  if (width == 1)
    return Gemv(type, w, x, y, m, k, stream);
  KQuantRows(type, w, x, y, m, k, width, stream);
}
// ---- end M4 (verify) ----

void Gemv(QuantType type, const void* w, const float* x, float* y,
          std::size_t m, std::size_t k, hipStream_t stream) {
  kq::LaunchGEMV(w, ToKernelType(type), x, y, m, k, stream);
  CheckLaunch("gemv");
}

void Q8KRoundTrip(const float* in, float* out, std::size_t rows,
                  std::size_t width, hipStream_t stream) {
  if (!rows)
    return;
  if (width % 256)
    throw std::invalid_argument(
        "Muse-Glimmer GGUF: Q8_K round trip needs whole 256-value blocks");
  Q8KRoundTripKernel<<<dim3(static_cast<unsigned>(width / 256),
                            static_cast<unsigned>(rows)),
                       256, 0, stream>>>(in, out, width);
  CheckLaunch("q8_k round trip");
}

}  // namespace muse_glimmer::gguf_ops
