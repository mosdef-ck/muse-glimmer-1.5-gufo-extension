// What the device DFlash drafter allocates, computed before any allocation and
// printed (the "device bytes claimed" line). Own work (MIT). HIP-free;
// CPU-tested by muse_glimmer.dflash_plan.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "muse_glimmer/draft/dflash_files.hpp"

namespace muse_glimmer::draft_plan {

// Rows of one context chunk (AppendContext): four groups of sixteen.
inline constexpr std::size_t kChunkRows = 64;
// Rows of the block pass (Propose): one group of sixteen, the drafter's block
// size; [anchor, mask * n] with n <= 15 is padded to it.
inline constexpr std::size_t kBlockRows = 16;

struct MemoryPlan {
  std::uint64_t weights = 0;       // every tensor as stored in the file
  std::uint64_t kv_cache = 0;      // K and V of every layer: a ring of
                                   // SwaRingCapacity positions when the
                                   // config slides, else context + block
  std::uint64_t rope_tables = 0;   // FP32 cos and sin, context + block rows
  std::uint64_t activations = 0;   // one context chunk and one block pass
  std::uint64_t per_position = 0;  // K/V bytes per context position
  std::uint64_t Total() const {
    return weights + kv_cache + rope_tables + activations;
  }
};

// `weight_bytes` is DflashFiles::tensor_bytes(); `context` the positions the
// drafter's K/V holds (the target's context). The cache also holds the block's
// own K/V for one Propose (block_size rows past the context), as llama.cpp's
// drafter cache does between its write and the removal after the draft.
MemoryPlan PlanMemory(const DflashConfig& config, std::uint64_t weight_bytes,
                      std::size_t context, bool kv_fp32);

// One log line: total and parts in bytes and GB, the per-position K/V cost.
std::string DescribeMemory(const MemoryPlan& plan, std::size_t context,
                           bool kv_fp32);

}  // namespace muse_glimmer::draft_plan
