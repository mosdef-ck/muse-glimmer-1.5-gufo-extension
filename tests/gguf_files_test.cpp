// muse_glimmer.gguf_files (CPU, own work, MIT): the GGUF binding and the
// engine's HIP-free plan. Builds small muse-glimmer GGUF images in memory
// and checks that the valid one parses to the expected configuration and
// tensor table and that every mutation is refused; checks chunking, key
// ranges, RoPE tables and the memory claim; with GUFO_MUSE_GLIMMER_GGUF (the
// directory holding the three GGUF files) also opens the real main file and
// checks its 731 tensors and the official configuration. Without the
// variable the real part is skipped (the test still passes).
//
//   gguf_files_test [--real]   --real: only the real-file part; exit 77
//                              when GUFO_MUSE_GLIMMER_GGUF is unset
#include "muse_glimmer/gguf/gguf_files.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "muse_glimmer/gguf/components.hpp"
#include "muse_glimmer/gguf/gguf_config.hpp"
#include "muse_glimmer/gguf/gguf_plan.hpp"
#include "tests/support/gguf_builder.hpp"
#include "tests/support/muse_files_env.hpp"

namespace {
using namespace muse_glimmer;
using testing::GgufBuilder;
using testing::TinyGguf;
namespace plan = gguf_plan;

int failures = 0;

void Expect(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::cerr << "FAIL: " << what << "\n";
  }
}

GgufFiles Parse(const GgufBuilder& b, bool official = false) {
  const auto image = b.Build();
  GgufOpenOptions options;
  options.require_official = official;
  return ParseGgufImage(image, "tiny.gguf", options);
}

void ExpectRefused(const std::string& label,
                   const std::function<void(GgufBuilder&)>& mutate,
                   const std::string& needle = {}) {
  auto b = TinyGguf();
  mutate(b);
  try {
    (void)Parse(b);
    Expect(false, "mutation accepted: " + label);
  } catch (const std::invalid_argument& error) {
    const std::string what = error.what();
    Expect(needle.empty() || what.find(needle) != std::string::npos,
           label + ": message '" + what + "' lacks '" + needle + "'");
  } catch (const std::exception& error) {
    Expect(false, label + ": wrong exception type: " + error.what());
  }
}

void TinyModel() {
  const auto files = Parse(TinyGguf());
  const auto& c = files.config;
  Expect(c.layers == 4 && c.hidden == 256 && c.mlp == 512 && c.heads == 2 &&
             c.kv_heads == 1 && c.head_dim == 128 && c.vocab == 32 &&
             c.window == 8,
         "tiny dimensions");
  Expect(c.rms_eps == 1e-5F && c.post_norm_eps == 1e-8F &&
             c.rope_theta == 500000.0F && c.rope_theta_swa == 500000.0F &&
             c.softcap == 20.0F && c.logit_scale == 0.19611613F,
         "tiny scalars");
  Expect(c.sliding.size() == 4 && c.sliding[0] && c.sliding[1] &&
             c.sliding[2] && !c.sliding[3],
         "pattern 4: layers 0-2 sliding, 3 full");
  Expect(c.UsesRope(0) && !c.UsesRope(3), "RoPE on sliding layers only");
  Expect(c.bos == 30 && c.eos == 31 && c.eot == -1 && c.add_bos, "special ids");
  Expect(files.tensors.size() == 3 + 4 * kGgufTensorsPerLayer, "tensor count");
  Expect(files.chat_template == "{{ messages }}", "chat template");
  Expect(files.Find(GgufRole::kOutput).type == QuantType::kQ5_K &&
             files.Find(GgufRole::kAttnV, 0).type == QuantType::kQ8_0 &&
             files.Find(GgufRole::kFfnDown, 0).type == QuantType::kQ6_K &&
             files.Find(GgufRole::kAttnOutput, 3).type == QuantType::kQ5_K &&
             files.Find(GgufRole::kAttnQNorm, 2).type == QuantType::kF32,
         "types bound per tensor");
  // ggml order: dims[0] is the row width (input side).
  const auto& o = files.Find(GgufRole::kAttnOutput, 1);
  Expect(o.cols() == 256 && o.rows() == 256 && o.row_bytes() == 144,
         "attn_output is [q width -> hidden]");
  const auto& down = files.Find(GgufRole::kFfnDown, 1);
  Expect(
      down.cols() == 512 && down.rows() == 256 && down.row_bytes() == 2 * 144,
      "ffn_down is [mlp -> hidden]");
  const auto& embd = files.Find(GgufRole::kTokenEmbd);
  Expect(embd.cols() == 256 && embd.rows() == 32 && embd.bytes == 32 * 144,
         "token_embd [hidden x vocab]");
  Expect(GgufTensorName(GgufRole::kAttnGate, 7) == "blk.7.attn_gate.weight" &&
             GgufTensorName(GgufRole::kPostFfwNorm, 0) ==
                 "blk.0.post_ffw_norm.weight" &&
             GgufTensorName(GgufRole::kOutput) == "output.weight",
         "tensor names");
  std::uint64_t sum = 0;
  for (const auto& t : files.tensors)
    sum += t.bytes;
  Expect(sum == files.weight_bytes, "weight bytes add up");
  Expect(files.TypeSummary() == "F32 25, Q8_0 1, Q4_K 30, Q5_K 2, Q6_K 1",
         "type summary: " + files.TypeSummary());

  // The b11719 converter writes the pattern as one bool per layer.
  auto array = TinyGguf();
  array.BoolArray("muse-glimmer.attention.sliding_window_pattern",
                  {true, false, true, false});
  const auto alt = Parse(array).config;
  Expect(alt.sliding == std::vector<bool>({true, false, true, false}),
         "pattern as a per-layer array");
  auto swa = TinyGguf();
  swa.F32("muse-glimmer.rope.freq_base_swa", 10000.0F);
  const auto swa_config = Parse(swa).config;
  Expect(
      swa_config.RopeTheta(0) == 10000.0F && swa_config.rope_theta == 500000.0F,
      "rope.freq_base_swa on sliding layers");
  try {
    (void)Parse(TinyGguf(), true);
    Expect(false, "tiny accepted as the official model");
  } catch (const std::invalid_argument&) {
  }
}

void Refusals() {
  const std::string a = "muse-glimmer.";
  ExpectRefused(
      "unknown model key",
      [&](GgufBuilder& b) { b.U32(a + "attention.new_thing", 1); },
      "attention.new_thing");
  ExpectRefused(
      "foreign key prefix",
      [](GgufBuilder& b) { b.U32("llama.block_count", 4); },
      "llama.block_count");
  ExpectRefused(
      "architecture",
      [](GgufBuilder& b) { b.Str("general.architecture", "llama"); },
      "general.architecture");
  ExpectRefused("quantization version", [](GgufBuilder& b) {
    b.U32("general.quantization_version", 1);
  });
  ExpectRefused(
      "missing head count",
      [&](GgufBuilder& b) { b.Remove(a + "attention.head_count"); },
      "head_count");
  ExpectRefused("kv heads do not divide", [&](GgufBuilder& b) {
    b.U32(a + "attention.head_count_kv", 3);
  });
  ExpectRefused(
      "partial RoPE",
      [&](GgufBuilder& b) { b.U32(a + "rope.dimension_count", 64); },
      "rope.dimension_count");
  ExpectRefused("value length", [&](GgufBuilder& b) {
    b.U32(a + "attention.value_length", 64);
  });
  ExpectRefused(
      "tokenizer model",
      [](GgufBuilder& b) { b.Str("tokenizer.ggml.model", "llama"); },
      "tokenizer.ggml.model");
  ExpectRefused("bos outside vocabulary", [](GgufBuilder& b) {
    b.U32("tokenizer.ggml.bos_token_id", 32);
  });
  ExpectRefused("pattern array too short", [&](GgufBuilder& b) {
    b.BoolArray(a + "attention.sliding_window_pattern", {true, false});
  });
  ExpectRefused(
      "Q4_0 matrix",
      [](GgufBuilder& b) {
        b.Tensor("blk.1.attn_q.weight", {256, 256}, 2,
                 std::vector<std::byte>(256 * 8 * 18));
      },
      "blk.1.attn_q.weight");
  ExpectRefused(
      "F32 matrix",
      [](GgufBuilder& b) {
        b.Tensor("blk.1.attn_q.weight", {256, 256}, 0,
                 std::vector<std::byte>(256 * 256 * 4));
      },
      "blk.1.attn_q.weight");
  ExpectRefused(
      "quantized norm",
      [](GgufBuilder& b) {
        b.Tensor("blk.2.ffn_norm.weight", {256}, 12,
                 std::vector<std::byte>(144));
      },
      "blk.2.ffn_norm.weight");
  ExpectRefused(
      "transposed matrix",
      [](GgufBuilder& b) {
        b.Tensor("blk.1.ffn_up.weight", {512, 256}, 12,
                 std::vector<std::byte>(256 * 2 * 144));
      },
      "blk.1.ffn_up.weight");
  ExpectRefused("missing tensor", [](GgufBuilder& b) {
    b.RemoveTensor("blk.3.post_ffw_norm.weight");
  });
  ExpectRefused("extra tensor", [](GgufBuilder& b) {
    b.Tensor("blk.0.extra.weight", {256}, 0, std::vector<std::byte>(1024));
  });
  ExpectRefused(
      "q norm of the hidden width",
      [](GgufBuilder& b) {
        b.Tensor("blk.0.attn_q_norm.weight", {256}, 0,
                 std::vector<std::byte>(1024));
      },
      "blk.0.attn_q_norm.weight");
  // A truncated image: the last tensor's bytes are missing.
  try {
    auto image = TinyGguf().Build();
    image.resize(image.size() - 4096);
    (void)ParseGgufImage(image, "cut.gguf", {false});
    Expect(false, "truncated image accepted");
  } catch (const std::invalid_argument&) {
  }
}

void Plan() {
  Expect(plan::PaddedRows(1) == 16 && plan::PaddedRows(16) == 16 &&
             plan::PaddedRows(17) == 32 && plan::PaddedRows(64) == 64,
         "rows padded to groups of sixteen");
  const auto chunks = plan::SplitAppend(10, 130, 8192);
  Expect(chunks.size() == 3 && chunks[0].begin == 0 && chunks[0].rows == 64 &&
             chunks[0].start == 10 && chunks[1].begin == 64 &&
             chunks[1].start == 74 && chunks[2].rows == 2 &&
             chunks[2].start == 138,
         "chunks of 64 rows");
  Expect(plan::SplitAppend(5, 0, 8).empty(), "empty append");
  bool threw = false;
  try {
    (void)plan::SplitAppend(8000, 193, 8192);
  } catch (const std::length_error&) {
    threw = true;
  }
  Expect(threw, "append past the context throws length_error");
  // llama.cpp is_masked_swa (STANDARD): masked when p - key >= window.
  Expect(plan::FirstKey(0, 2048) == 0 && plan::FirstKey(2047, 2048) == 0 &&
             plan::FirstKey(2048, 2048) == 1 &&
             plan::FirstKey(5000, 2048) == 2953 && plan::FirstKey(9, 0) == 0,
         "sliding key range");
  // Phase A: the sliding-window ring capacity.
  Expect(plan::kSwaRingSlack == 2048, "the ring slack is 2048");
  Expect(plan::SwaRingCapacity(1048576, 2048) == 4096 &&
             plan::SwaRingCapacity(8192, 2048) == 4096 &&
             plan::SwaRingCapacity(4096, 2048) == 4096 &&
             plan::SwaRingCapacity(100, 2048) == 100 &&
             plan::SwaRingCapacity(4096, 0) == 4096,
         "the ring holds the window plus slack, never past the context");
  Expect(plan::SwaRingCapacity(1048576, 2048) % plan::kAttentionTile == 0,
         "the ring capacity is a multiple of the attention tile");
  for (std::size_t p = 0; p < 40; ++p)
    for (std::size_t key = 0; key <= p; ++key) {
      const bool masked = p - key >= 8;
      Expect(masked == (key < plan::FirstKey(p, 8)),
             "window 8 mask at " + std::to_string(p));
    }

  std::vector<float> cosines, sines;
  plan::RopeTables(500000.0F, 128, 3, cosines, sines);
  Expect(cosines.size() == 3 * 64 && cosines[0] == 1.0F && sines[0] == 0.0F,
         "RoPE table at position 0");
  // The angle recurrence runs in double and only the stored cos and sin are
  // FP32 (an FP32 theta has an ULP above 0.03 near the 1048576 maximum), so
  // the check mirrors that arithmetic operation for operation.
  Expect(cosines[64] == static_cast<float>(std::cos(1.0)) &&
             sines[64] == static_cast<float>(std::sin(1.0)),
         "RoPE pair 0 at position 1");
  // ggml_rope_cache_init shape: theta *= pow(base, -2/dim) once per pair.
  double theta = 2.0;
  const double step = std::pow(500000.0, -2.0 / 128.0);
  for (std::size_t i = 0; i < 64; ++i) {
    Expect(cosines[128 + i] == static_cast<float>(std::cos(theta)) &&
               sines[128 + i] == static_cast<float>(std::sin(theta)),
           "RoPE recurrence pair " + std::to_string(i));
    theta *= step;
  }

  GgufTextConfig official;
  official.sliding.assign(52, false);
  for (std::size_t i = 0; i < 52; ++i)
    official.sliding[i] = i % 4 != 3;
  const auto reject_mixed = [&](bool fp32) {
    try {
      (void)plan::PlanMemory(official, 0, 8192, fp32, false, true);
      Expect(false, "mixed KV accepted incompatible settings");
    } catch (const std::invalid_argument&) {
    }
  };
  reject_mixed(false);
  official.train_context = gguf::kContext15;
  reject_mixed(true);
  // Phase A: the 39 sliding layers keep a ring of SwaRingCapacity
  // positions, the 13 global layers the whole context.
  const auto mixed = plan::PlanMemory(official, 0, 32768, false, false, true);
  Expect(mixed.kv_cache ==
             2ULL * (13 * 32768 * plan::kGlobalKvRowBytes +
                     39 * plan::SwaRingCapacity(32768, 2048) * 256 * 2) +
                13 * plan::GlobalBlockCount(32768) *
                    plan::kGlobalBlockBoundBytes,
         "mixed global and sliding cache allocation");
  const auto memory =
      plan::PlanMemory(official, 15'865'000'000ULL, 8192, false, false);
  Expect(memory.kv_cache ==
             2ULL * (13 * 8192 + 39 * plan::SwaRingCapacity(8192, 2048)) *
                 256 *
                 2,
         "binary16 K/V bytes at 8192, ring on the sliding layers");
  Expect(memory.rope_tables == 2ULL * 8192 * 64 * 4, "RoPE table bytes");
  const auto fp32 = plan::PlanMemory(official, 0, 8192, true, false);
  Expect(fp32.kv_cache == 2 * memory.kv_cache, "FP32 K/V doubles the cache");
  std::cout << plan::DescribeMemory(memory, 8192, false) << "\n";
  for (const std::size_t context : {4096, 8192, 16384, 32768}) {
    const auto m =
        plan::PlanMemory(official, 15'865'000'000ULL, context, false, false);
    std::printf("context %zu: K/V %.3f GB, total %.3f GB\n", context,
                m.kv_cache / 1e9, m.Total() / 1e9);
  }

  // 1M context (plan::kMaxContext): the claim, the split at the very
  // edge of the context and the RoPE tables at the maximum position.
  Expect(plan::kMaxContext == 1048576, "the plan maximum is the native 1M");
  const auto max_fp16 =
      plan::PlanMemory(official, 15'865'000'000ULL, 1048576, false, false);
  Expect(max_fp16.kv_cache ==
             2ULL * (13 * 1048576 + 39 * plan::SwaRingCapacity(1048576, 2048)) *
                 256 * 2,
         "binary16 K/V bytes at 1048576");
  Expect(max_fp16.rope_tables == 2ULL * 1048576 * 64 * 4,
         "RoPE table bytes at 1048576");
  const auto max_q4 = plan::PlanMemory(official, 15'865'000'000ULL, 1048576,
                                       false, false, true);
  Expect(max_q4.kv_cache ==
             2ULL * (13 * 1048576 * plan::kGlobalKvRowBytes +
                     39 * plan::SwaRingCapacity(1048576, 2048) * 256 * 2) +
                13 * plan::GlobalBlockCount(1048576) *
                    plan::kGlobalBlockBoundBytes,
         "Q4 global K/V bytes at 1048576");
  Expect(max_q4.rope_tables == 2ULL * 1048576 * 64 * 4,
         "Q4 RoPE table bytes at 1048576");
  const auto edge = plan::SplitAppend(1048568, 8, 1048576);
  Expect(edge.size() == 1 && edge[0].begin == 0 && edge[0].rows == 8 &&
             edge[0].start == 1048568 && !edge[0].fast,
         "the last 8 positions split as one exact chunk");
  threw = false;
  try {
    (void)plan::SplitAppend(1048568, 9, 1048576);
  } catch (const std::length_error&) {
    threw = true;
  }
  Expect(threw, "one position past 1048576 throws length_error");
  const auto fast_full = plan::SplitFastAppend(
      0, 1048576, 1048576, plan::kFastChunkRows, plan::kFastMinRows);
  std::size_t fast_rows = 0;
  for (const auto& chunk : fast_full) {
    fast_rows += chunk.rows;
    Expect(chunk.fast && chunk.rows == plan::kFastChunkRows &&
               chunk.start == chunk.begin,
           "a fast chunk of the 1048576 context");
  }
  Expect(fast_full.size() == 1024 && fast_rows == 1048576 &&
             fast_full.back().begin + fast_full.back().rows == 1048576,
         "the whole 1048576 context in 1024 fast chunks");
  const auto fast_edge = plan::SplitFastAppend(
      1048568, 8, 1048576, plan::kFastChunkRows, plan::kFastMinRows);
  Expect(fast_edge.size() == 1 && fast_edge[0].rows == 8 &&
             fast_edge[0].start == 1048568 && !fast_edge[0].fast,
         "a short append at the context edge stays on the exact route");
  plan::RopeTables(500000.0F, 128, 1048576, cosines, sines);
  Expect(cosines.size() == 1048576ULL * 64 && sines.size() == 1048576ULL * 64,
         "one RoPE row per position up to 1048576");
  // The last row (p = 1048575) against the double recurrence, mirroring the
  // arithmetic operation for operation: only the stored cos and sin are FP32.
  const double max_step = std::pow(500000.0, -2.0 / 128.0);
  double max_theta = 1048575.0;
  for (std::size_t i = 0; i < 64; ++i) {
    const float want_cos = static_cast<float>(std::cos(max_theta));
    const float want_sin = static_cast<float>(std::sin(max_theta));
    Expect(cosines[1048575ULL * 64 + i] == want_cos &&
               sines[1048575ULL * 64 + i] == want_sin,
           "RoPE pair " + std::to_string(i) + " at the 1048576 maximum");
    max_theta *= max_step;
  }
}

int Real() {
  if (!muse_test::AnyMainConfigured())
    return 77;
  auto main = muse_test::MainFileVariable();
  if (!main)
    main = FindMainGguf(*muse_test::DirectoryVariable());
  Expect(main.has_value(),
         "a muse-glimmer GGUF in GUFO_MUSE_GLIMMER_GGUF_FILE or "
         "GUFO_MUSE_GLIMMER_GGUF");
  if (!main)
    return 1;
  const auto files = OpenGgufFiles(*main);
  const auto& c = files.config;
  std::cout << main->filename().string() << ": " << files.tensors.size()
            << " tensors (" << files.TypeSummary() << "), "
            << files.weight_bytes << " weight bytes, file type "
            << files.file_type << "\n";
  Expect(files.tensors.size() == 731, "731 tensors");
  Expect(c.layers == 52 && c.hidden == 6656 && c.vocab == 202048 &&
             c.window == 2048 && c.sliding[0] && !c.sliding[3] &&
             c.sliding[50] && !c.sliding[51],
         "official configuration");
  Expect(files.Find(GgufRole::kAttnQNorm, 0).dims ==
             std::vector<std::uint64_t>({128}),
         "q norm per head");
  Expect(!files.chat_template.empty(), "chat template present");
  for (const auto& t : files.tensors)
    Expect(IsVectorRole(t.role) == (t.type == QuantType::kF32),
           t.name + ": vectors F32, matrices blocks");
  // Accounting follows the file: the claim's weights are the sum of this
  // file's tensors, and the model id follows its tensor types.
  std::uint64_t summed = 0;
  for (const auto& t : files.tensors)
    summed += t.bytes;
  Expect(summed == files.weight_bytes, "weight bytes are the sum of the tensors");
  const auto m = plan::PlanMemory(c, files.weight_bytes, 8192, false, false);
  Expect(m.weights == files.weight_bytes, "the claim holds this file's weights");
  std::cout << plan::DescribeMemory(m, 8192, false) << "\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc > 1 && std::string(argv[1]) == "--real") {
      const int status = Real();
      if (status)
        return status;
    } else {
      TinyModel();
      Refusals();
      Plan();
      const int real = Real();
      if (real == 77)
        std::cout << "real GGUF part skipped (GUFO_MUSE_GLIMMER_GGUF_FILE and GUFO_MUSE_GLIMMER_GGUF unset)\n";
    }
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << "\n";
    return 1;
  }
  if (failures) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "gguf_files: ok\n";
  return 0;
}
