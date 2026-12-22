// Own work (MIT); see drafter_plan.hpp.
#include "muse_glimmer/draft/hip/drafter_plan.hpp"

#include <cstdio>

#include "muse_glimmer/gguf/gguf_plan.hpp"  // SwaRingCapacity

namespace muse_glimmer::draft_plan {

MemoryPlan PlanMemory(const DflashConfig& c, std::uint64_t weight_bytes,
                      std::size_t context, bool kv_fp32) {
  const std::uint64_t f = sizeof(float);
  const std::uint64_t element = kv_fp32 ? 4 : 2;
  const std::uint64_t positions = std::uint64_t{context} + c.block_size;
  // Every DFlash-2 block slides (the released drafter keeps a window of
  // 2048), so the K/V of a block is a ring of gguf_plan::SwaRingCapacity
  // positions -- the window plus slack, rounded up to whole attention tiles --
  // and not the whole context. The RoPE tables still hold one row per
  // position, past the whole context.
  const std::size_t kv_positions =
      c.sliding_window
          ? gguf_plan::SwaRingCapacity(context + c.block_size, c.sliding_window)
          : context + c.block_size;
  MemoryPlan plan;
  plan.weights = weight_bytes;
  plan.per_position = std::uint64_t{c.blocks} * 2 * c.kv_width() * element;
  plan.kv_cache = plan.per_position * kv_positions;
  plan.rope_tables = 2 * positions * (c.head_dim / 2) * f;
  // Context chunk: features [64][feature width], fused and normed rows
  // [64][hidden] twice, K and V [64][kv width]. Block pass: residual, branch
  // [16][hidden], q and attention [16][q width], gate and up [16][ffn].
  plan.activations =
      f * (kChunkRows * c.feature_width() + 2 * kChunkRows * c.hidden +
           2 * kChunkRows * c.kv_width() + kBlockRows * c.hidden +
           2 * kBlockRows * c.q_width() + 2 * kBlockRows * c.ffn);
  // DFlash-2 projects to a private 16-row logits buffer and shares the
  // feature scratch with the convolution and selector kernels.
  if (c.dflash2)
    plan.activations += f * kBlockRows * c.kVocab;
  return plan;
}

std::string DescribeMemory(const MemoryPlan& plan, std::size_t context,
                           bool kv_fp32) {
  char line[512];
  const auto gb = [](std::uint64_t bytes) { return double(bytes) / 1e9; };
  std::snprintf(
      line, sizeof line,
      "Muse-Glimmer DFlash drafter: device claim %llu bytes (%.3f GB): "
      "weights as stored %llu, %s K/V %llu for %zu positions (%llu bytes "
      "per position), RoPE tables %llu, activations %llu",
      static_cast<unsigned long long>(plan.Total()), gb(plan.Total()),
      static_cast<unsigned long long>(plan.weights),
      kv_fp32 ? "FP32" : "binary16",
      static_cast<unsigned long long>(plan.kv_cache), context,
      static_cast<unsigned long long>(plan.per_position),
      static_cast<unsigned long long>(plan.rope_tables),
      static_cast<unsigned long long>(plan.activations));
  return line;
}

}  // namespace muse_glimmer::draft_plan
