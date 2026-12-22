// Own work (MIT); see gguf_plan.hpp.
#include "muse_glimmer/gguf/gguf_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include "muse_glimmer/gguf/components.hpp"

namespace muse_glimmer::gguf_plan {

std::vector<Chunk> SplitAppend(std::size_t length, std::size_t count,
                               std::size_t context) {
  if (length > context || count > context - length)
    throw std::length_error(
        "Muse-Glimmer GGUF engine: " + std::to_string(length) + " + " +
        std::to_string(count) + " positions exceed the context of " +
        std::to_string(context));
  std::vector<Chunk> chunks;
  for (std::size_t begin = 0; begin < count; begin += kChunkRows) {
    const auto rows = std::min(kChunkRows, count - begin);
    chunks.push_back({begin, rows, length + begin});
  }
  return chunks;
}

std::vector<Chunk> SplitFastAppend(std::size_t length, std::size_t count,
                                   std::size_t context, std::size_t chunk_rows,
                                   std::size_t min_rows) {
  if (!min_rows || min_rows > chunk_rows || chunk_rows > kFastMaxChunkRows)
    throw std::invalid_argument(
        "Muse-Glimmer GGUF fast prefill: need 1 <= minimum rows (" +
        std::to_string(min_rows) + ") <= chunk rows (" +
        std::to_string(chunk_rows) +
        ") <= " + std::to_string(kFastMaxChunkRows));
  auto chunks = SplitAppend(length, count, context);
  if (count < min_rows)
    return chunks;
  chunks.clear();
  std::size_t begin = 0;
  while (count - begin >= min_rows) {
    const auto rows = std::min(chunk_rows, count - begin);
    chunks.push_back({begin, rows, length + begin, true});
    begin += rows;
  }
  for (; begin < count; begin += kChunkRows) {
    const auto rows = std::min(kChunkRows, count - begin);
    chunks.push_back({begin, rows, length + begin, false});
  }
  return chunks;
}

MemoryPlan PlanMemory(const GgufTextConfig& c, std::uint64_t weight_bytes,
                      std::size_t context, bool kv_fp32, bool keep_all_rows,
                      bool q4_kv) {
  MemoryPlan plan;
  const std::uint64_t f = 4;
  const std::uint64_t kv_element = kv_fp32 ? 4 : 2;
  plan.weights = weight_bytes;
  if (q4_kv) {
    RequireOfficialConfig(c);
    if (c.train_context != gguf::kContext15)
      throw std::invalid_argument("Q4 global KV requires Muse Glimmer 1.5");
    if (kv_fp32)
      throw std::invalid_argument("Q4 global KV requires binary16 local KV");
  }
  // The sliding layers keep a ring of SwaRingCapacity positions (the engine
  // wraps positions into it); the global layers keep the whole context. With
  // q4_kv the global layers' rows are the packed Q4 ones and the sliding
  // layers binary16.
  std::uint64_t global_positions = 0;
  std::uint64_t ring_positions = 0;
  std::size_t global_layers = 0;
  for (std::size_t l = 0; l < c.layers; ++l) {
    if (l < c.sliding.size() && c.sliding[l])
      ring_positions += SwaRingCapacity(context, c.window);
    else {
      global_positions += context;
      ++global_layers;
    }
  }
  plan.kv_cache = q4_kv
                      ? 2ULL * (global_positions * kGlobalKvRowBytes +
                                ring_positions * c.kv_width() * kv_element)
                      : 2ULL * (global_positions + ring_positions) *
                            c.kv_width() * kv_element;
  if (q4_kv)
    // Phase 5: the exact per-block key bounds of every global layer --
    // GlobalBlockCount(context) * kGlobalBlockBoundBytes bytes each, about
    // 218 MB over the 13 layers at the 1M context.
    plan.kv_cache +=
        global_layers * GlobalBlockCount(context) * kGlobalBlockBoundBytes;
  plan.rope_tables = 2ULL * context * (c.head_dim / 2) * f;
  const std::uint64_t r = kChunkRows;
  // x, norm, branch (hidden); q, gate, attention (q width); k, v (kv
  // width); mlp gate and up; ids and override rows.
  plan.activations = r * f *
                         (3ULL * c.hidden + 3ULL * c.q_width() +
                          2ULL * c.kv_width() + 2ULL * c.mlp) +
                     r * 4 + r * c.hidden * f;
  plan.head = kHeadRows * f * (c.hidden + c.vocab) + kHeadRows * 4;
  plan.kept_rows =
      static_cast<std::uint64_t>(keep_all_rows ? std::max(context, kKeepRows)
                                               : kKeepRows) *
      c.hidden * f;
  return plan;
}

std::string DescribeMemory(const MemoryPlan& p, std::size_t context,
                           bool kv_fp32, bool q4_kv) {
  const auto gb = [](std::uint64_t bytes) {
    char text[32];
    std::snprintf(text, sizeof text, "%.3f GB",
                  static_cast<double>(bytes) / 1e9);
    return std::string(text);
  };
  return "Muse-Glimmer GGUF engine: device memory claim " + gb(p.Total()) +
         " (" + std::to_string(p.Total()) + " bytes): weights " +
         gb(p.weights) + ", K/V cache " + gb(p.kv_cache) + " (" +
         std::to_string(context) + " positions, " +
         (q4_kv     ? "Q4 global, binary16 sliding"
          : kv_fp32 ? "FP32"
                    : "binary16") +
         "), RoPE tables " + gb(p.rope_tables) + ", activations " +
         gb(p.activations) + ", head " + gb(p.head) + ", kept rows " +
         gb(p.kept_rows) +
         (p.fast_prefill ? ", fast prefill " + gb(p.fast_prefill) : "");
}

std::uint64_t ChunkActivationBytes(const GgufTextConfig& c, std::size_t rows) {
  // The same terms as PlanMemory's activations.
  const std::uint64_t f = 4;
  const std::uint64_t r = rows;
  return r * f *
             (3ULL * c.hidden + 3ULL * c.q_width() + 2ULL * c.kv_width() +
              2ULL * c.mlp) +
         r * 4 + r * c.hidden * f;
}

FastPrefillPlan PlanFastPrefill(const GgufTextConfig& c,
                                std::size_t chunk_rows) {
  if (chunk_rows < kChunkRows || chunk_rows > kFastMaxChunkRows ||
      chunk_rows % kChunkRows)
    throw std::invalid_argument(
        "Muse-Glimmer GGUF fast prefill: chunk rows must be a multiple of " +
        std::to_string(kChunkRows) + " up to " +
        std::to_string(kFastMaxChunkRows) + ", not " +
        std::to_string(chunk_rows));
  // The projections: q and gate (q width x hidden), k and v (kv width x
  // hidden), attention output (hidden x q width), FFN gate and up (mlp x
  // hidden), FFN down (hidden x mlp). The head never takes this route.
  const std::uint64_t h = c.hidden, q = c.q_width(), kv = c.kv_width(),
                      m = c.mlp;
  const std::uint64_t largest = std::max({q * h, kv * h, m * h});
  const std::uint64_t widest_in = std::max({h, q, m});
  const std::uint64_t widest_out = std::max({q, kv, h, m});
  FastPrefillPlan plan;
  plan.chunk_rows = chunk_rows;
  plan.weight_scratch = largest * 2;
  plan.input_bf16 = chunk_rows * widest_in * 2;
  plan.output_bf16 = chunk_rows * widest_out * 2;
  plan.activations =
      ChunkActivationBytes(c, chunk_rows) - ChunkActivationBytes(c, kChunkRows);
  plan.blas_workspace = kFastBlasWorkspaceBytes;
  return plan;
}

std::string DescribeFastPrefill(const FastPrefillPlan& p) {
  const auto gb = [](std::uint64_t bytes) {
    char text[32];
    std::snprintf(text, sizeof text, "%.3f GB",
                  static_cast<double>(bytes) / 1e9);
    return std::string(text);
  };
  return "Muse-Glimmer GGUF fast prefill: chunks of up to " +
         std::to_string(p.chunk_rows) + " rows, claim " + gb(p.Total()) + " (" +
         std::to_string(p.Total()) + " bytes): BF16 weight scratch " +
         gb(p.weight_scratch) + ", BF16 chunk input " + gb(p.input_bf16) +
         ", BF16 chunk output " + gb(p.output_bf16) +
         " (allocated only without FP32 output), chunk activations " +
         gb(p.activations) + ", hipBLASLt workspace " + gb(p.blas_workspace);
}

void RopeTables(float base, std::size_t dim, std::size_t positions,
                std::vector<float>& cosines, std::vector<float>& sines) {
  if (dim % 2 || !dim)
    throw std::invalid_argument("RoPE dimension must be even");
  const auto half = dim / 2;
  cosines.assign(positions * half, 0.0F);
  sines.assign(positions * half, 0.0F);
  // The angle is computed in double: at positions near the 1048576 maximum an
  // FP32 theta has an ULP above 0.03, and the per-pair recurrence would smear
  // the angle. Only the stored cos and sin are rounded to FP32.
  const double theta_scale =
      std::pow(static_cast<double>(base), -2.0 / static_cast<double>(dim));
  for (std::size_t p = 0; p < positions; ++p) {
    double theta = static_cast<double>(p);
    for (std::size_t i = 0; i < half; ++i) {
      cosines[p * half + i] = static_cast<float>(std::cos(theta));
      sines[p * half + i] = static_cast<float>(std::sin(theta));
      theta *= theta_scale;
    }
  }
}

}  // namespace muse_glimmer::gguf_plan
